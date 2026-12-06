#!/usr/bin/env python3
"""Analyze MetalAV1 Phase 1 JSON benchmark output and render Markdown tables."""

import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <bench_results.json>", file=sys.stderr)
        return 1

    path = Path(sys.argv[1])
    data = json.loads(path.read_text())
    dev = data["device"]
    cfg = data["config"]

    print(f"### Hardware: {dev['gpu_name']} ({dev['cpu_threads']} CPU threads, "
          f"SIMD={dev['simd_width']}, Unified={dev['unified_memory']}, "
          f"SVT-AV1 linked={dev['svt_av1_linked']})")
    print(f"Config: warmup={cfg['warmup']}, iters={cfg['iters']} (median ms reported)\n")

    print("| Workload | NEON 1T (ms) | NEON MT (ms) | SVT-AV1 MT (ms) | Metal Kernel (ms) | Metal Wall (ms) | p95 (ms) | Speedup vs NEON MT | Speedup vs SVT MT | Throughput (GPix/s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for r in data["benchmarks"]:
        mw = r["metal_wall_ms"]
        mk = r["metal_kernel_ms"]
        n1 = r["neon_1t_ms"]
        nm = r["neon_mt_ms"]
        svt = r["svt_mt_ms"]
        p95 = r["metal_wall_p95_ms"]
        spd_mt = nm / mw if mw > 0 and nm > 0 else 0.0
        spd_svt = svt / mw if mw > 0 and svt > 0 else 0.0
        gpix = (r["pixel_ops"] / (mw * 1e6)) if mw > 0 else 0.0

        n1_s = f"{n1:.2f}" if n1 > 0 else "—"
        svt_s = f"{svt:.2f}" if svt > 0 else "—"
        spd_svt_s = f"**{spd_svt:.2f}x**" if spd_svt > 0 else "—"
        print(f"| {r['name']} | {n1_s} | {nm:.2f} | {svt_s} | {mk:.2f} | {mw:.2f} | {p95:.2f} | **{spd_mt:.2f}x** | {spd_svt_s} | {gpix:.1f} |")

    hybrids = [r for r in data["benchmarks"] if r.get("hybrid_wall_ms", 0) > 0]
    if hybrids:
        print("\n### Hybrid Concurrent CPU+GPU Split (60% Metal / 40% NEON MT)\n")
        print("| Workload | NEON MT (ms) | Metal Wall (ms) | Hybrid Wall (ms) | Hybrid vs NEON MT | Hybrid vs Metal |")
        print("|---|---:|---:|---:|---:|---:|")
        for r in hybrids:
            hw = r["hybrid_wall_ms"]
            mw = r["metal_wall_ms"]
            nm = r["neon_mt_ms"]
            print(f"| {r['name']} | {nm:.2f} | {mw:.2f} | {hw:.2f} | **{nm / hw:.2f}x** | {mw / hw:.2f}x |")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
