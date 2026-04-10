"""
hpc_pipeline.py — Phase 2: HPC Pipeline (Audio Ingestion → GPU STFT → Checkpoint)

Demonstrates:
  1. Parallel CPU audio ingestion (16 cores via multiprocessing)
  2. GPU-accelerated batched STFT (RTX 5060 Ti)
  3. Deterministic HDF5 checkpoint save (gzip-compressed)
  4. MPI distribution across cloud nodes (each with dedicated GPU)

Usage:
    # Single-process (debugging / test mode)
    python hpc_pipeline.py --split train --test-mode

    # MPI across cloud nodes (each node has its own GPU)
    mpiexec -n 4 python hpc_pipeline.py --split train
    mpiexec -n 4 python hpc_pipeline.py --split val
    mpiexec -n 4 python hpc_pipeline.py --split test
"""

import os, csv, time, logging, argparse
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import torch
import h5py
import librosa

from config import (
    SEED, SAMPLE_RATE, N_FFT, HOP_LENGTH, WIN_LENGTH,
    PRE_EMPHASIS, N_CPU_WORKERS, GPU_BATCH_STFT, USE_AMP,
    CHECKPOINT_DIR, LOG_DIR, DATA_DIR
)

# ── Reproducibility ────────────────────────────────────────────────────────
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR,        exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | RANK%(rank)s | %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, 'phase2_pipeline.log')),
        logging.StreamHandler(),
    ]
)


class RankFilter(logging.Filter):
    def __init__(self, rank): self.rank = rank
    def filter(self, record):
        record.rank = self.rank
        return True


# ────────────────────────────────────────────────────────────────────────────
# Stage 1+3: CPU — Load .npy chunk + Pre-emphasis
# ────────────────────────────────────────────────────────────────────────────

def _load_and_preprocess(npy_path: str):
    try:
        audio = np.load(npy_path).astype(np.float32)
        # Pre-emphasis filter (standard speech processing)
        audio = np.append(audio[0], audio[1:] - PRE_EMPHASIS * audio[:-1])
        return audio.astype(np.float32)
    except Exception:
        return None


def cpu_load_batch(npy_paths: list, n_workers: int) -> list:
    with Pool(processes=n_workers) as pool:
        results = pool.map(_load_and_preprocess, npy_paths)
    return [r for r in results if r is not None]


# ────────────────────────────────────────────────────────────────────────────
# Stage 4: GPU — Batched STFT (RTX 5060 Ti)
# ────────────────────────────────────────────────────────────────────────────

def gpu_stft_batch(audio_list: list, device: torch.device,
                   batch_size: int = GPU_BATCH_STFT) -> np.ndarray:
    """
    GPU-accelerated batched STFT.
    Returns: log_mag float32 array, shape (N_chunks, T_frames, 257)
    """
    window       = torch.hann_window(WIN_LENGTH, device=device)
    all_log_mags = []

    for i in range(0, len(audio_list), batch_size):
        batch   = audio_list[i:i + batch_size]
        max_len = max(len(a) for a in batch)
        padded  = np.stack([np.pad(a, (0, max_len - len(a))) for a in batch])

        tensor = (torch.tensor(padded, dtype=torch.float32)
                  .pin_memory().to(device, non_blocking=True))

        with torch.amp.autocast('cuda', enabled=USE_AMP):
            stft = torch.stft(
                tensor,
                n_fft          = N_FFT,
                hop_length     = HOP_LENGTH,
                win_length     = WIN_LENGTH,
                window         = window,
                return_complex = True,
            )

        mag     = stft.abs().permute(0, 2, 1)          # (B, T, 257)
        log_mag = torch.log1p(mag).cpu().numpy().astype(np.float32)
        all_log_mags.append(log_mag)

    torch.cuda.empty_cache()
    return np.concatenate(all_log_mags, axis=0)         # (N, T, 257)


# ────────────────────────────────────────────────────────────────────────────
# Stage 5: CPU — Spectral Statistics
# ────────────────────────────────────────────────────────────────────────────

def compute_spectral_stats(audio: np.ndarray) -> np.ndarray:
    centroid  = librosa.feature.spectral_centroid(
                    y=audio, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH)
    rolloff   = librosa.feature.spectral_rolloff(
                    y=audio, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH)
    bandwidth = librosa.feature.spectral_bandwidth(
                    y=audio, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH)
    flatness  = librosa.feature.spectral_flatness(
                    y=audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return np.vstack([centroid, rolloff, bandwidth, flatness]).T.astype(np.float32)


def _stats_worker(audio): return compute_spectral_stats(audio)


def cpu_compute_stats_batch(audio_list: list) -> list:
    with Pool(processes=min(N_CPU_WORKERS, len(audio_list))) as pool:
        return pool.map(_stats_worker, audio_list)


# ────────────────────────────────────────────────────────────────────────────
# Checkpoint Save
# Naming: checkpoints/<speaker_id>/<base>_ckpt<idx>.h5
# dataset.py looks up by (speaker_id, chunk_index) — see comments in dataset.py
# ────────────────────────────────────────────────────────────────────────────

def save_checkpoint(log_mag: np.ndarray, stats: np.ndarray,
                    speaker_id: str, source_path: str,
                    chunk_index: int) -> str:
    """
    Checkpoint definition (AI/HPC boundary):
      log_magnitude_spectra : (T_frames, 257) float32  — output of GPU STFT
      spectral_stats        : (T_frames, 4)   float32  — centroid/rolloff/bandwidth/flatness
    Everything after this (mel-filterbank, MFCC, deltas) is predicted by the AI model.

    File path: checkpoints/<speaker_id>/<base>_ckpt<chunk_index:06d>.h5
    chunk_index matches the chunk_index column in metadata CSVs.
    """
    spk_dir   = os.path.join(CHECKPOINT_DIR, speaker_id)
    os.makedirs(spk_dir, exist_ok=True)

    base      = os.path.splitext(os.path.basename(source_path))[0]
    ckpt_path = os.path.join(spk_dir, f'{base}_ckpt{chunk_index:06d}.h5')

    with h5py.File(ckpt_path, 'w') as f:
        f.create_dataset('log_magnitude_spectra', data=log_mag,
                         dtype='float32', compression='gzip', compression_opts=4)
        f.create_dataset('spectral_stats',        data=stats,
                         dtype='float32', compression='gzip', compression_opts=4)
        f.attrs.update({
            'n_fft':        N_FFT,
            'hop_length':   HOP_LENGTH,
            'sample_rate':  SAMPLE_RATE,
            'speaker_id':   speaker_id,
            'chunk_index':  chunk_index,
            'source':       source_path,
            'timestamp':    str(datetime.now()),
        })
    return ckpt_path


# ────────────────────────────────────────────────────────────────────────────
# MPI-aware pipeline runner
# ────────────────────────────────────────────────────────────────────────────

def run_pipeline(rank: int, world_size: int, file_records: list,
                 device: torch.device, log: logging.Logger):
    local_records = file_records[rank::world_size]
    log.info(f'Assigned {len(local_records)} files '
             f'(total={len(file_records)}, rank={rank}/{world_size})')

    timing        = {'load_s': 0.0, 'stft_s': 0.0, 'stats_s': 0.0, 'save_s': 0.0}
    n_checkpoints = 0
    LOAD_BATCH    = N_CPU_WORKERS * 4

    for batch_start in range(0, len(local_records), LOAD_BATCH):
        batch_records = local_records[batch_start:batch_start + LOAD_BATCH]
        npy_paths     = [r['filename']    for r in batch_records]
        speaker_ids   = [r['speaker_id']  for r in batch_records]
        chunk_indices = [int(r['chunk_index']) for r in batch_records]

        # Stage 1+3: parallel CPU load
        t0 = time.perf_counter()
        audio_list = cpu_load_batch(npy_paths, N_CPU_WORKERS)
        timing['load_s'] += time.perf_counter() - t0

        if not audio_list:
            continue

        # Stage 4: GPU STFT
        t0 = time.perf_counter()
        log_mags = gpu_stft_batch(audio_list, device)   # (N, T, 257)
        timing['stft_s'] += time.perf_counter() - t0

        # Stage 5: CPU spectral stats
        t0 = time.perf_counter()
        stats_list = cpu_compute_stats_batch(audio_list)
        timing['stats_s'] += time.perf_counter() - t0

        # Save checkpoints
        t0 = time.perf_counter()
        for rec, log_mag, stats, chunk_idx in zip(
                batch_records, log_mags, stats_list, chunk_indices):
            n_frames      = log_mag.shape[0]
            stats_trimmed = stats[:n_frames]
            save_checkpoint(
                log_mag     = log_mag,
                stats       = stats_trimmed,
                speaker_id  = rec['speaker_id'],
                source_path = rec['filename'],
                chunk_index = chunk_idx,
            )
            n_checkpoints += 1
        timing['save_s'] += time.perf_counter() - t0

        log.info(f'Progress: '
                 f'{min(batch_start + LOAD_BATCH, len(local_records))}'
                 f'/{len(local_records)}')

    total_s = sum(timing.values())
    log.info(
        f'Rank {rank} done | checkpoints={n_checkpoints} | '
        f'load={timing["load_s"]:.1f}s stft={timing["stft_s"]:.1f}s '
        f'stats={timing["stats_s"]:.1f}s save={timing["save_s"]:.1f}s '
        f'total={total_s:.1f}s'
    )
    return n_checkpoints, timing


# ────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Phase 2: HPC Pipeline')
    parser.add_argument('--split', choices=['all', 'train', 'val', 'test'],
                        default='all')
    parser.add_argument('--test-mode', action='store_true',
                        help='Process only first 10 files')
    args = parser.parse_args()

    # MPI setup
    try:
        from mpi4py import MPI
        comm       = MPI.COMM_WORLD
        rank       = comm.Get_rank()
        world_size = comm.Get_size()
        use_mpi    = True
    except ImportError:
        rank, world_size, use_mpi = 0, 1, False

    log = logging.getLogger(__name__)
    for h in log.handlers + logging.root.handlers:
        h.addFilter(RankFilter(rank))
    log.setLevel(logging.INFO)

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for Phase 2.')
    device = torch.device('cuda')

    if rank == 0:
        log.info(f'GPU: {torch.cuda.get_device_name(0)}  '
                 f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')

    # Load metadata CSV
    csv_path = os.path.join(DATA_DIR, f'metadata_{args.split}.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'Metadata CSV not found: {csv_path}')

    with open(csv_path, newline='', encoding='utf-8') as f:
        file_records = list(csv.DictReader(f))

    if args.test_mode:
        file_records = file_records[:10]

    if rank == 0:
        log.info('=' * 60)
        log.info(f'Phase 2 — HPC Pipeline')
        log.info(f'  Split      : {args.split}  ({len(file_records)} files)')
        log.info(f'  MPI ranks  : {world_size}')
        log.info(f'  GPU batch  : {GPU_BATCH_STFT}')
        log.info(f'  CPU workers: {N_CPU_WORKERS}')
        log.info('=' * 60)

    t_wall = time.perf_counter()
    n_ckpts, timing = run_pipeline(rank, world_size, file_records, device, log)

    all_counts = comm.gather(n_ckpts, root=0) if use_mpi else [n_ckpts]

    if rank == 0:
        total_ckpts = sum(all_counts)
        wall_time   = time.perf_counter() - t_wall
        summary = (
            f'\n{"=" * 60}\n'
            f'Phase 2 — {args.split} split COMPLETE\n'
            f'  Checkpoints saved : {total_ckpts}\n'
            f'  Wall time         : {wall_time:.1f}s\n'
            f'  Throughput        : {total_ckpts/wall_time:.1f} checkpoints/sec\n'
            f'  Checkpoint dir    : {CHECKPOINT_DIR}\n'
            f'{"=" * 60}'
        )
        log.info(summary)
        with open(os.path.join(LOG_DIR, f'phase2_timing_{args.split}.txt'), 'w') as f:
            f.write(summary)


if __name__ == '__main__':
    main()
