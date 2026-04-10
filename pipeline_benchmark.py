"""
pipeline_benchmark.py — Phase 2: Checkpoint throughput & validity check.

Reads all generated checkpoints, verifies shapes and attributes,
and reports throughput + total disk size.

Run after hpc_pipeline.py:
    python pipeline_benchmark.py
"""

import os, glob, time, json
import numpy as np
import h5py
from config import CHECKPOINT_DIR, LOG_DIR, N_FFT

os.makedirs(LOG_DIR, exist_ok=True)


def validate_checkpoint(path: str) -> dict:
    """Validate one checkpoint file — shapes, dtypes, required attributes."""
    issues = []
    info   = {}

    try:
        with h5py.File(path, 'r') as f:
            # Check required datasets
            required = ['log_magnitude_spectra', 'spectral_stats']
            for key in required:
                if key not in f:
                    issues.append(f'Missing dataset: {key}')

            if 'log_magnitude_spectra' in f:
                lm = f['log_magnitude_spectra']
                info['lm_shape'] = tuple(lm.shape)
                info['lm_dtype'] = str(lm.dtype)
                # Expect (T_frames, 257) — 257 = N_FFT//2 + 1
                if len(lm.shape) != 2 or lm.shape[1] != N_FFT // 2 + 1:
                    issues.append(
                        f'log_magnitude_spectra shape {lm.shape} '
                        f'(expected (T, {N_FFT//2+1}))'
                    )
                # Check for NaN/Inf
                data = lm[:]
                if np.isnan(data).any():
                    issues.append('NaN values in log_magnitude_spectra')
                if np.isinf(data).any():
                    issues.append('Inf values in log_magnitude_spectra')

            if 'spectral_stats' in f:
                ss = f['spectral_stats']
                info['ss_shape'] = tuple(ss.shape)
                if len(ss.shape) != 2 or ss.shape[1] != 4:
                    issues.append(
                        f'spectral_stats shape {ss.shape} (expected (T, 4))'
                    )

            # Check required attributes
            for attr in ['n_fft', 'hop_length', 'sample_rate', 'speaker_id']:
                if attr not in f.attrs:
                    issues.append(f'Missing attribute: {attr}')

            info['speaker_id'] = f.attrs.get('speaker_id', 'unknown')

    except Exception as e:
        issues.append(f'File read error: {e}')

    info['valid']  = len(issues) == 0
    info['issues'] = issues
    info['size_kb'] = os.path.getsize(path) / 1024
    return info


def main():
    print('=' * 60)
    print('Phase 2 — Checkpoint Benchmark & Validation')
    print('=' * 60)

    ckpt_files = glob.glob(
        os.path.join(CHECKPOINT_DIR, '**', '*.h5'), recursive=True
    )

    if not ckpt_files:
        print(f'\n❌  No checkpoint files found in {CHECKPOINT_DIR}')
        print('    Run hpc_pipeline.py first.')
        return

    print(f'\nFound {len(ckpt_files)} checkpoint files.')

    # Throughput benchmark — time how fast we can read all checkpoints
    t0 = time.perf_counter()
    total_frames = 0
    total_size_mb = 0.0
    n_valid = 0
    n_invalid = 0
    speakers = set()
    sample_info = None
    issues_found = []

    for path in ckpt_files:
        info = validate_checkpoint(path)
        total_size_mb += info['size_kb'] / 1024
        speakers.add(info.get('speaker_id', 'unknown'))

        if info['valid']:
            n_valid += 1
            if 'lm_shape' in info:
                total_frames += info['lm_shape'][0]
            if sample_info is None:
                sample_info = info
        else:
            n_invalid += 1
            issues_found.extend(info['issues'])

    dt = time.perf_counter() - t0

    # Report
    print(f'\n{"─" * 40}')
    print(f'{"Valid checkpoints":30s}: {n_valid}/{len(ckpt_files)}')
    print(f'{"Invalid checkpoints":30s}: {n_invalid}')
    print(f'{"Unique speakers":30s}: {len(speakers)}')
    print(f'{"Total frames":30s}: {total_frames:,}')
    print(f'{"Total checkpoint size":30s}: {total_size_mb:.2f} MB')
    print(f'{"Read throughput":30s}: {len(ckpt_files)/dt:.0f} files/sec')
    print(f'{"Frame throughput":30s}: {total_frames/dt:,.0f} frames/sec')
    print(f'{"Avg size per checkpoint":30s}: {(total_size_mb*1024)/len(ckpt_files):.1f} KB')

    if sample_info:
        print(f'\nSample checkpoint:')
        print(f'  log_magnitude_spectra : {sample_info.get("lm_shape")}  '
              f'{sample_info.get("lm_dtype")}')
        print(f'  spectral_stats        : {sample_info.get("ss_shape")}')

    if issues_found:
        print(f'\n⚠️  Issues found:')
        for issue in set(issues_found):
            print(f'  - {issue}')
    else:
        print(f'\n✓  All checkpoints valid')

    # Save benchmark results
    results = {
        'n_checkpoints':   len(ckpt_files),
        'n_valid':         n_valid,
        'n_invalid':       n_invalid,
        'total_frames':    total_frames,
        'total_size_mb':   round(total_size_mb, 3),
        'read_throughput_fps': round(len(ckpt_files)/dt, 1),
        'frame_throughput':    round(total_frames/dt, 0),
        'n_speakers':      len(speakers),
    }
    log_path = os.path.join(LOG_DIR, 'phase2_checkpoint_benchmark.json')
    with open(log_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f'\n✓  Results saved → {log_path}')
    print('=' * 60)
    if n_invalid == 0:
        print('PHASE 2 CHECKPOINT VALIDATION: PASSED ✅')
    else:
        print('PHASE 2 CHECKPOINT VALIDATION: ❌ ISSUES FOUND — check log')
    print('=' * 60)


if __name__ == '__main__':
    main()
