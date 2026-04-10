"""
benchmark_cpu.py — Phase 0: CPU audio-loading throughput benchmark.

Generates synthetic WAV-like data and measures how fast the CPU can
load + decode audio files at different worker counts.
Results are saved to logs/phase0_benchmark.txt.

Run: python benchmark_cpu.py
"""

import os, time, json, numpy as np
from multiprocessing import Pool
from config import LOG_DIR, SAMPLE_RATE

os.makedirs(LOG_DIR, exist_ok=True)

# ── Synthetic audio generator (avoids needing real files for Phase 0) ──────
SYNTHETIC_DIR = os.path.join('data', 'synthetic_wav')
N_FILES       = 200
DURATION_SEC  = 3


def _generate_synthetic_wavs():
    """Write N_FILES small .npy files simulating 3-second mono audio."""
    os.makedirs(SYNTHETIC_DIR, exist_ok=True)
    for i in range(N_FILES):
        path = os.path.join(SYNTHETIC_DIR, f'audio_{i:04d}.npy')
        if not os.path.exists(path):
            audio = np.random.randn(SAMPLE_RATE * DURATION_SEC).astype(np.float32)
            np.save(path, audio)


def _load_file(path: str) -> int:
    """Simulate loading + basic normalisation of one audio file."""
    y = np.load(path)
    peak = np.max(np.abs(y)) + 1e-8
    y = (y / peak).astype(np.float32)
    return len(y)


def run_benchmark() -> dict:
    _generate_synthetic_wavs()
    files = [
        os.path.join(SYNTHETIC_DIR, f)
        for f in sorted(os.listdir(SYNTHETIC_DIR))
        if f.endswith('.npy')
    ][:N_FILES]

    results = {}
    print(f"\n{'Worker count':>14} | {'Files/sec':>10} | {'Total time':>10}")
    print("-" * 42)

    for n_workers in [1, 4, 8, 16]:
        t0 = time.perf_counter()
        with Pool(processes=n_workers) as pool:
            pool.map(_load_file, files)
        dt = time.perf_counter() - t0
        fps = len(files) / dt
        results[n_workers] = {'files_per_sec': round(fps, 2), 'total_sec': round(dt, 3)}
        print(f"{n_workers:>14} | {fps:>10.1f} | {dt:>9.3f}s")

    return results


if __name__ == '__main__':
    print("=" * 50)
    print("Phase 0 — CPU Throughput Benchmark")
    print(f"  Files: {N_FILES} × {DURATION_SEC}s synthetic audio")
    print("=" * 50)

    results = run_benchmark()

    best = max(results.items(), key=lambda x: x[1]['files_per_sec'])
    print(f"\n✓ Best: {best[0]} workers → {best[1]['files_per_sec']:.1f} files/sec")

    log_path = os.path.join(LOG_DIR, 'phase0_benchmark.json')
    existing = {}
    if os.path.exists(log_path):
        with open(log_path) as f:
            existing = json.load(f)
    existing['cpu'] = results
    with open(log_path, 'w') as f:
        json.dump(existing, f, indent=2)
    print(f"✓ Results saved → {log_path}")
