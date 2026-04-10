"""
monitor_gpu.py — Live GPU temperature / utilisation / VRAM monitor.
Run in a SEPARATE terminal while training or running the HPC pipeline.

Usage:  python monitor_gpu.py
        python monitor_gpu.py --interval 2   (poll every 2 seconds)
"""

import subprocess, time, argparse, sys

WARN_TEMP  = 83   # °C — print warning
LIMIT_TEMP = 85   # °C — suggest batch size reduction

def query_gpu():
    cmd = [
        'nvidia-smi',
        '--query-gpu=timestamp,name,temperature.gpu,utilization.gpu,'
                     'utilization.memory,memory.used,memory.total,power.draw',
        '--format=csv,noheader,nounits',
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    parts = [p.strip() for p in result.stdout.strip().split(',')]
    return {
        'timestamp':  parts[0],
        'name':       parts[1],
        'temp_c':     int(parts[2]),
        'gpu_util':   int(parts[3]),
        'mem_util':   int(parts[4]),
        'mem_used_mb':int(parts[5]),
        'mem_total_mb':int(parts[6]),
        'power_w':    float(parts[7]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--interval', type=float, default=5.0,
                        help='Poll interval in seconds (default: 5)')
    args = parser.parse_args()

    print("GPU Monitor — press Ctrl+C to stop\n")
    print(f"{'Time':>8} | {'Temp':>6} | {'GPU%':>5} | {'MEM%':>5} | "
          f"{'VRAM Used':>10} | {'Power':>7}")
    print("-" * 60)

    try:
        while True:
            info = query_gpu()
            if info is None:
                print("nvidia-smi unavailable", file=sys.stderr)
                time.sleep(args.interval)
                continue

            ts   = info['timestamp'].split(' ')[1][:8]
            vram = f"{info['mem_used_mb']}/{info['mem_total_mb']} MB"
            row  = (f"{ts:>8} | {info['temp_c']:>4}°C | {info['gpu_util']:>4}% | "
                    f"{info['mem_util']:>4}% | {vram:>10} | {info['power_w']:>5.1f}W")

            if info['temp_c'] >= LIMIT_TEMP:
                row += "  ⚠️  THERMAL LIMIT — reduce batch size!"
            elif info['temp_c'] >= WARN_TEMP:
                row += "  ⚠️  Approaching thermal limit"

            print(row)
            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\nMonitor stopped.")


if __name__ == '__main__':
    main()
