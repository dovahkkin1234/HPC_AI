"""
benchmark_gpu.py — Phase 0: GPU STFT throughput benchmark.

Measures raw STFT throughput at batch sizes 64/128/256/512.
Results guide the GPU_BATCH_STFT setting in config.py.
Results are appended to logs/phase0_benchmark.json.

Run: python benchmark_gpu.py
"""

import os, time, json
import torch
from config import LOG_DIR, N_FFT, HOP_LENGTH, SAMPLE_RATE

os.makedirs(LOG_DIR, exist_ok=True)

WARMUP_ITERS = 10
BENCH_ITERS  = 50
AUDIO_LEN    = SAMPLE_RATE * 3   # 3-second segments


def run_benchmark() -> dict:
    if not torch.cuda.is_available():
        print("❌  No CUDA GPU detected. Cannot run GPU benchmark.")
        return {}

    device      = torch.device('cuda')
    device_name = torch.cuda.get_device_name(0)
    total_vram  = torch.cuda.get_device_properties(0).total_memory / 1e9

    print(f"\n{'Batch size':>12} | {'Seg/sec':>10} | {'VRAM used':>10} | {'ms/iter':>9}")
    print("-" * 52)

    window  = torch.hann_window(N_FFT, device=device)
    results = {}

    for batch_size in [64, 128, 256, 512]:
        audio = torch.randn(batch_size, AUDIO_LEN, device=device)

        # Warm-up
        for _ in range(WARMUP_ITERS):
            torch.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH,
                       window=window, return_complex=True)
        torch.cuda.synchronize()

        # Benchmark
        t0 = time.perf_counter()
        for _ in range(BENCH_ITERS):
            _ = torch.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH,
                           window=window, return_complex=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        segs_per_sec = (BENCH_ITERS * batch_size) / dt
        ms_per_iter  = (dt / BENCH_ITERS) * 1000
        vram_used    = torch.cuda.memory_allocated() / 1e9

        # Check we're not OOM-adjacent (> 90% VRAM)
        safe = vram_used < total_vram * 0.90
        flag = "✓" if safe else "⚠ near limit"

        print(f"{batch_size:>12} | {segs_per_sec:>10.0f} | {vram_used:>8.2f} GB | "
              f"{ms_per_iter:>7.1f}ms  {flag}")

        results[str(batch_size)] = {
            'segments_per_sec': round(segs_per_sec, 1),
            'vram_gb':          round(vram_used, 3),
            'ms_per_iter':      round(ms_per_iter, 2),
            'safe':             safe,
        }

        torch.cuda.empty_cache()

    return results, device_name, round(total_vram, 2)


if __name__ == '__main__':
    print("=" * 55)
    print("Phase 0 — GPU STFT Throughput Benchmark")
    print(f"  n_fft={N_FFT}  hop_length={HOP_LENGTH}  "
          f"audio_len={AUDIO_LEN // SAMPLE_RATE}s")
    print("=" * 55)

    out = run_benchmark()
    if not out:
        exit(1)

    results, device_name, total_vram = out

    # Recommend best safe batch size
    safe_batches = {int(k): v for k, v in results.items() if v['safe']}
    if safe_batches:
        best_batch = max(safe_batches, key=lambda k: safe_batches[k]['segments_per_sec'])
        print(f"\n✓ Recommended GPU_BATCH_STFT = {best_batch}  "
              f"({safe_batches[best_batch]['segments_per_sec']:.0f} segs/sec, "
              f"{safe_batches[best_batch]['vram_gb']:.2f} GB VRAM)")
        print(f"  → Update GPU_BATCH_STFT in config.py if different from 256")

    # Save results
    log_path = os.path.join(LOG_DIR, 'phase0_benchmark.json')
    existing = {}
    if os.path.exists(log_path):
        with open(log_path) as f:
            existing = json.load(f)

    existing['gpu'] = {
        'device':     device_name,
        'total_vram': total_vram,
        'results':    results,
    }
    with open(log_path, 'w') as f:
        json.dump(existing, f, indent=2)
    print(f"✓ Results saved → {log_path}")
