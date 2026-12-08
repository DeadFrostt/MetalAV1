#!/usr/bin/env python3
"""Interleaved speed matrix: several clips x presets x CRFs, variants run round-robin, best (minimum) wall time kept.

  python3 scripts/ab_matrix.py --presets 6 7 --crfs 30 --rounds 4 --json out.json \\
      --variant up=METALAV1_GPU=0 --variant g= --variant a=METALAV1_CDF_INHERIT=0  clipA.y4m clipB.y4m

The minimum over interleaved rounds is robust against a desktop that is doing other things (medians are not, with
bursts lasting several encodes). The first variant is the baseline of the printed ratios. Sizes are printed so that
identical bitstreams are visible ("=" when equal to the baseline).
"""
import argparse, json, os, subprocess, time

ap = argparse.ArgumentParser()
ap.add_argument("clips", nargs="+")
ap.add_argument("--enc", default="build/metalav1/bin/metalav1_enc")
ap.add_argument("--presets", nargs="+", type=int, required=True)
ap.add_argument("--crfs", nargs="+", type=int, default=[30])
ap.add_argument("--rounds", type=int, default=4)
ap.add_argument("--variant", action="append", required=True, help="name=ENV=VAL,ENV=VAL (empty = defaults)")
ap.add_argument("--json", default="")
a = ap.parse_args()
variants = []
for v in a.variant:
    name, envs = v.split("=", 1)
    variants.append((name, dict(kv.split("=", 1) for kv in envs.split(",") if kv)))
res = []
for clip in a.clips:
    with open(clip, "rb") as f:
        hdr = f.readline().split()
        w = int([t for t in hdr if t.startswith(b"W")][0][1:]); h = int([t for t in hdr if t.startswith(b"H")][0][1:])
        hlen = f.tell(); f.readline(); flen = f.tell() - hlen
    n = (os.path.getsize(clip) - hlen) // (flen + w * h * 3 // 2)
    subprocess.run(["cat", clip], stdout=subprocess.DEVNULL)  # page cache
    for p in a.presets:
        for crf in a.crfs:
            best = {name: 1e9 for name, _ in variants}; size = {}
            for _ in range(a.rounds):
                for name, env in variants:
                    out = f"/tmp/abm_{os.getpid()}_{name}.ivf"
                    t0 = time.perf_counter()
                    subprocess.run([a.enc, "-i", clip, "--preset", str(p), "--crf", str(crf), "--progress", "0",
                                    "--allow-mmap-file", "0", "-b", out], env=dict(os.environ, **env),
                                   capture_output=True, check=True)
                    best[name] = min(best[name], time.perf_counter() - t0)
                    size[name] = os.path.getsize(out); os.remove(out)
            base = variants[0][0]
            row = {"clip": os.path.basename(clip)[:-4], "preset": p, "crf": crf, "frames": n,
                   "fps": {k: n / v for k, v in best.items()}, "bytes": size}
            res.append(row)
            cells = " ".join(f"{k} {best[base] / best[k]:.3f}" + ("=" if size[k] == size[base] else
                             f"({(size[k] / size[base] - 1) * 100:+.1f}%)") for k, _ in variants[1:])
            print(f"{row['clip']:<24} P{p:<2} crf{crf} {base} {n / best[base]:6.1f} fps | {cells}", flush=True)
            if a.json:
                json.dump(res, open(a.json, "w"), indent=1)
