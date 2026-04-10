"""
prepare_dataset.py — Phase 1: Dataset Preprocessing

Usage:
    python prepare_dataset.py --dataset vctk
    python prepare_dataset.py --dataset vctk --test-mode --n-files 10
    python prepare_dataset.py --dataset librispeech
    python prepare_dataset.py --dataset custom
"""

import os, csv, time, random, argparse, logging
import numpy as np
import librosa
from multiprocessing import Pool
from tqdm import tqdm
from config import (
    SEED, SAMPLE_RATE, CHUNK_SAMPLES, HOP_SAMPLES,
    N_CPU_WORKERS, RAW_DIR, PROCESSED_DIR, DATA_DIR, LOG_DIR, VCTK_ROOT
)

random.seed(SEED)
np.random.seed(SEED)

os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, 'phase1_preprocessing.log')),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger(__name__)


# ── File discovery ─────────────────────────────────────────────────────────

def _collect_files(dataset: str) -> list:
    files = []

    if dataset == 'vctk':
        import glob
        all_flac = glob.glob(
            os.path.join(VCTK_ROOT, '**/*.flac'), recursive=True
        )
        for f in all_flac:
            basename = os.path.basename(f)
            # mic1 only — mic2 is a backup recording, skip to avoid duplicates
            if 'mic1' in basename:
                speaker_id = os.path.basename(os.path.dirname(f))  # e.g. p225
                files.append((f, speaker_id))

    elif dataset == 'librispeech':
        libri_root = os.path.join(RAW_DIR, 'LibriSpeech', 'train-clean-100')
        for speaker_id in os.listdir(libri_root):
            spk_dir = os.path.join(libri_root, speaker_id)
            if not os.path.isdir(spk_dir):
                continue
            for chapter in os.listdir(spk_dir):
                chap_dir = os.path.join(spk_dir, chapter)
                if not os.path.isdir(chap_dir):
                    continue
                for fname in os.listdir(chap_dir):
                    if fname.endswith('.flac'):
                        files.append((os.path.join(chap_dir, fname), speaker_id))

    elif dataset == 'custom':
        for root, _, fnames in os.walk(RAW_DIR):
            for fname in fnames:
                if fname.lower().endswith(('.wav', '.flac', '.mp3')):
                    speaker_id = os.path.basename(root)
                    files.append((os.path.join(root, fname), speaker_id))

    log.info(f'Found {len(files)} audio files for dataset="{dataset}"')
    return files


# ── Per-file worker ────────────────────────────────────────────────────────

def _process_file(args: tuple) -> list:
    wav_path, speaker_id = args
    metadata = []
    try:
        # Load and resample to 16 kHz (VCTK is 48 kHz — librosa handles this)
        y, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)

        # Normalize to -3 dBFS
        peak = np.max(np.abs(y)) + 1e-8
        y    = (y / peak * (10 ** (-3 / 20))).astype(np.float32)

        if len(y) < CHUNK_SAMPLES:
            return []  # too short — skip

        chunk_idx = 0
        start     = 0
        while start + CHUNK_SAMPLES <= len(y):
            chunk = y[start:start + CHUNK_SAMPLES]

            spk_out_dir = os.path.join(PROCESSED_DIR, speaker_id)
            os.makedirs(spk_out_dir, exist_ok=True)

            base     = os.path.splitext(os.path.basename(wav_path))[0]
            out_path = os.path.join(spk_out_dir, f'{base}_chunk{chunk_idx:04d}.npy')
            np.save(out_path, chunk)

            metadata.append({
                'filename':    out_path,
                'speaker_id':  speaker_id,
                'duration_s':  CHUNK_SAMPLES / SAMPLE_RATE,
                'sample_rate': SAMPLE_RATE,
                'source':      wav_path,
            })
            chunk_idx += 1
            start     += (CHUNK_SAMPLES - HOP_SAMPLES)

    except Exception as e:
        return [{'error': str(e), 'source': wav_path}]

    return metadata


# ── Speaker-disjoint split ─────────────────────────────────────────────────

def _speaker_disjoint_split(metadata, train_frac=0.80, val_frac=0.10):
    speakers = sorted({r['speaker_id'] for r in metadata if 'error' not in r})
    random.shuffle(speakers)
    n = len(speakers)

    if n < 3:
        log.warning(f'Only {n} speakers — all assigned to train.')
        return metadata, [], []

    n_test  = max(1, int(n * (1 - train_frac - val_frac)))
    n_val   = max(1, int(n * val_frac))
    n_train = n - n_val - n_test

    train_spk = set(speakers[:n_train])
    val_spk   = set(speakers[n_train:n_train + n_val])
    test_spk  = set(speakers[n_train + n_val:])

    train = [r for r in metadata if r.get('speaker_id') in train_spk]
    val   = [r for r in metadata if r.get('speaker_id') in val_spk]
    test  = [r for r in metadata if r.get('speaker_id') in test_spk]
    return train, val, test


# ── CSV writer — adds global chunk_index for dataset.py ───────────────────

def _write_csv(rows, path):
    if not rows:
        # Write empty file with headers so downstream scripts don't crash
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['chunk_index', 'filename', 'speaker_id',
                             'duration_s', 'sample_rate', 'source'])
        return

    with open(path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['chunk_index'] + [k for k in rows[0].keys() if k != 'error']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(rows):
            r = {k: v for k, v in row.items() if k != 'error'}
            r['chunk_index'] = idx
            writer.writerow(r)


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',
                        choices=['vctk', 'librispeech', 'custom'],
                        default='vctk')
    parser.add_argument('--test-mode', action='store_true')
    parser.add_argument('--n-files',   type=int, default=10)
    args = parser.parse_args()

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    log.info('=' * 60)
    log.info('Phase 1 — Dataset Preprocessing')
    log.info(f'  Dataset:     {args.dataset}')
    log.info(f'  Sample rate: {SAMPLE_RATE} Hz')
    log.info(f'  Chunk:       {CHUNK_SAMPLES/SAMPLE_RATE:.1f}s  '
             f'Hop: {HOP_SAMPLES/SAMPLE_RATE:.1f}s')
    log.info(f'  CPU workers: {N_CPU_WORKERS}')
    log.info('=' * 60)

    t_start   = time.time()
    file_list = _collect_files(args.dataset)

    if args.test_mode:
        file_list = file_list[:args.n_files]
        log.info(f'Test mode: processing {len(file_list)} files only.')

    if not file_list:
        log.error('No audio files found. Check VCTK_ROOT in config.py')
        return

    log.info(f'Processing {len(file_list)} files with {N_CPU_WORKERS} workers...')
    all_metadata = []
    with Pool(processes=N_CPU_WORKERS) as pool:
        for result in tqdm(pool.imap_unordered(_process_file, file_list),
                           total=len(file_list), desc='Preprocessing'):
            all_metadata.extend(result)

    good = [r for r in all_metadata if 'error' not in r]
    bad  = [r for r in all_metadata if 'error'     in r]
    log.info(f'Chunks created: {len(good)}  |  Errors: {len(bad)}')
    if bad:
        log.warning(f'First error: {bad[0]}')

    train, val, test = _speaker_disjoint_split(good)

    _write_csv(good,  os.path.join(DATA_DIR, 'metadata_all.csv'))
    _write_csv(train, os.path.join(DATA_DIR, 'metadata_train.csv'))
    _write_csv(val,   os.path.join(DATA_DIR, 'metadata_val.csv'))
    _write_csv(test,  os.path.join(DATA_DIR, 'metadata_test.csv'))

    elapsed = time.time() - t_start
    summary = (
        f'\n{"=" * 60}\n'
        f'Phase 1 complete in {elapsed:.1f}s\n'
        f'  Total chunks : {len(good)}\n'
        f'  Train chunks : {len(train)} '
        f'({len({r["speaker_id"] for r in train})} speakers)\n'
        f'  Val chunks   : {len(val)}   '
        f'({len({r["speaker_id"] for r in val})} speakers)\n'
        f'  Test chunks  : {len(test)}  '
        f'({len({r["speaker_id"] for r in test})} speakers)\n'
        f'  Metadata CSVs: data/metadata_{{all,train,val,test}}.csv\n'
        f'{"=" * 60}'
    )
    log.info(summary)
    with open(os.path.join(LOG_DIR, 'phase1_summary.txt'), 'w') as f:
        f.write(summary)


if __name__ == '__main__':
    main()
