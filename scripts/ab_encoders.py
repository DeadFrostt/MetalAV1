#!/usr/bin/env python3
"""Interleaved A/B of encoder variants on long clips (buffered input, wall-clock fps).

  python3 scripts/ab_encoders.py --presets 8 10 12 --frames 600 --runs 3 \\
      --variant old="METALAV1_GPU=0 build/pgo_old/bin/metalav1_enc" \\
      --variant new="METALAV1_GPU=0 build/metalav1-pgo/bin/metalav1_enc --lp 8"

Runs are interleaved (A, B, A, B, ...) so thermal / page-cache drift hits every variant equally.
Reports the median fps, all runs, and an md5 prefix (identical md5 = identical bitstream).
"""
import argparse, hashlib, os, shlex, statistics, subprocess, tempfile, time

ap = argparse.ArgumentParser()
ap.add_argument("--presets", nargs="+", type=int, required=True)
ap.add_argument("--frames", type=int, default=600)
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--crf", type=int, default=36)
ap.add_argument("--clips", nargs="+", default=["build/test_clips/loop3_pedestrian_1080p.y4m",
                                              "build/test_clips/loop3_park_joy_1080p.y4m"])
ap.add_argument("--variant", action="append", required=True, help='name="ENV=.. /path/enc [args]"')
a = ap.parse_args()

variants = []
for v in a.variant:
    name, cmd = v.split("=", 1)
    toks = shlex.split(cmd)
    env = dict(os.environ)
    while toks and "=" in toks[0] and not toks[0].startswith("-"):
        k, val = toks.pop(0).split("=", 1)
        env[k] = val
    variants.append((name, env, toks))

work = tempfile.mkdtemp(prefix="mav1_ab_")
for clip in a.clips:
    for p in a.presets:
        res = {n: [] for n, _, _ in variants}
        md = {}
        for _ in range(a.runs):
            for name, env, toks in variants:
                out = os.path.join(work, f"{name}.ivf")
                cmd = toks + ["-i", clip, "-n", str(a.frames), "--preset", str(p), "--crf", str(a.crf),
                              "--progress", "0", "--allow-mmap-file", "0", "-b", out]
                t0 = time.perf_counter()
                r = subprocess.run(cmd, env=env, capture_output=True)
                dt = time.perf_counter() - t0
                if r.returncode:
                    print(f"FAIL {name}: {r.stderr.decode()[-300:]}")
                    continue
                res[name].append(a.frames / dt)
                md[name] = hashlib.md5(open(out, "rb").read()).hexdigest()[:8]
        base = None
        for name, _, _ in variants:
            m = statistics.median(res[name]) if res[name] else 0.0
            base = base or m
            print(f"{os.path.basename(clip)[:-4]:<24} P{p:<2} {name:<14} median {m:7.1f} fps "
                  f"({m / base:5.3f}x)  runs {' '.join(f'{x:.0f}' for x in res[name])}  md5 {md.get(name)}",
                  flush=True)
