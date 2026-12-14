"""Scaling study for hypotheses H3 (time linear in length) and H4 (memory flat when streamed).

Each (method, length) point runs in its own subprocess so peak resident memory is not polluted by
allocator reuse from earlier points. Results go to benchmarks/results/ as JSON with the host and
library versions; the log-log slope of latency and memory against length is the test statistic.

    python benchmarks/scaling_study.py
    python benchmarks/scaling_study.py --lengths 1024 4096 16384 --methods subq_stream softmax_sdpa
"""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METHODS = ("subq_stream", "subq_whole", "softmax_sdpa", "softmax_naive")


def _measure(method: str, length: int, hidden: int, heads: int, segment: int, repeats: int) -> dict:
    import psutil
    import torch
    import torch.nn.functional as F

    # Benchmark the sources in this checkout, not whichever tree an editable install points at.
    sys.path.insert(0, str(ROOT / "python"))
    sys.meta_path[:] = [f for f in sys.meta_path if "_editable_skbc" not in type(f).__module__]
    from subq_audio.autograd import SubQLinearAttention

    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    head_dim = hidden // heads
    x = torch.randn(1, length, hidden)

    if method.startswith("subq"):
        layer = SubQLinearAttention(hidden, num_heads=heads).eval()

        def run():
            if method == "subq_stream":
                state = None
                for s in range(0, length, segment):
                    _, state = layer(x[:, s:s + segment], past_state=state, use_cache=True)
            else:
                layer(x)
    else:
        q, k, v = (torch.randn(1, heads, length, head_dim) for _ in range(3))

        def run():
            if method == "softmax_sdpa":
                F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                scores = (q @ k.transpose(-1, -2)) / math.sqrt(head_dim)
                mask = torch.ones(length, length, dtype=torch.bool).tril()
                scores = scores.masked_fill(~mask, float("-inf"))
                torch.softmax(scores, dim=-1) @ v

    proc = psutil.Process()
    base = proc.memory_info().rss
    peak = [base]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.001)

    # Memory comes from the first (cold) call: after a warm-up the allocator retains freed blocks,
    # which would hide the real working set. Timing uses the following calls.
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    run()
    stop.set()
    sampler.join()
    peak[0] = max(peak[0], proc.memory_info().rss)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    return {
        "method": method,
        "length": length,
        "latency_s_median": sorted(times)[len(times) // 2],
        "latency_s_min": min(times),
        "peak_rss_over_base_mb": (peak[0] - base) / 2**20,
    }


def _slope(xs, ys):
    lx, ly = [math.log(v) for v in xs], [math.log(max(v, 1e-12)) for v in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", nargs=2, metavar=("METHOD", "LENGTH"), help="internal: run one point")
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384, 32768, 65536])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-naive-length", type=int, default=8192,
                    help="the naive baseline materialises T*T scores; skip longer lengths")
    args = ap.parse_args()

    if args.point:
        res = _measure(args.point[0], int(args.point[1]), args.hidden, args.heads, args.segment, args.repeats)
        print(json.dumps(res))
        return 0

    import torch

    rows = []
    for method in args.methods:
        for length in args.lengths:
            if method == "softmax_naive" and length > args.max_naive_length:
                continue
            cmd = [sys.executable, __file__, "--point", method, str(length), "--hidden", str(args.hidden),
                   "--heads", str(args.heads), "--segment", str(args.segment), "--repeats", str(args.repeats)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                rows.append({"method": method, "length": length, "error": proc.stderr.strip()[-300:]})
                print(f"{method:14s} {length:7d}  FAILED", flush=True)
                continue
            row = json.loads(proc.stdout.strip().splitlines()[-1])
            rows.append(row)
            print(f"{method:14s} {length:7d}  {row['latency_s_median'] * 1e3:10.1f} ms  "
                  f"+{row['peak_rss_over_base_mb']:8.1f} MB", flush=True)

    fits = {}
    for method in args.methods:
        ok = [r for r in rows if r["method"] == method and "error" not in r]
        if len(ok) >= 3:
            xs = [r["length"] for r in ok]
            fits[method] = {
                "latency_slope": _slope(xs, [r["latency_s_median"] for r in ok]),
                # Memory slope is only meaningful above the sampler's noise floor.
                "memory_slope": _slope(xs, [max(r["peak_rss_over_base_mb"], 1.0) for r in ok]),
            }
    print("\nlog-log slopes (1.0 = linear, 2.0 = quadratic, 0.0 = constant):")
    for method, f in fits.items():
        print(f"  {method:14s} latency {f['latency_slope']:.2f}   memory {f['memory_slope']:.2f}")

    out = {
        "host": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "config": {k: getattr(args, k) for k in ("hidden", "heads", "segment", "repeats", "lengths", "methods")},
        "rows": rows,
        "fits": fits,
    }
    out_dir = ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"scaling_{platform.node()}_{time.strftime('%Y%m%d')}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
