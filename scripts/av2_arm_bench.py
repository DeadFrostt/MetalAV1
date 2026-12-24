#!/usr/bin/env python3
"""Compare two SVT-AV2 binaries that must give identical files: CPU and wall time in alternating runs.

  av2_arm_bench.py OLD NEW CLIPFOLDER OUT.json [--rounds 3] [--frames 65] [--tuned SWITCHES]
"""
import argparse, hashlib, json, os, subprocess, time

ap = argparse.ArgumentParser()
for n in ("old", "new", "clips", "out"):
    ap.add_argument(n)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--frames", type=int, default=65)
ap.add_argument("--tuned", default="")
a = ap.parse_args()
CLIPS = ["park_joy_1080p50", "crowd_run_1080p50", "pedestrian_area_1080p25", "snow_mnt_1080p", "red_kayak_1080p", "touchdown_pass_1080p"]
res = []
for clip in CLIPS:
    for label, ab in (("m5", ""), ("tuned", a.tuned)):
        t, md5 = {"old": [], "new": []}, {}
        for r in range(a.rounds):
            for who in (("old", "new") if r % 2 == 0 else ("new", "old")):
                out, t0 = a.out + ".ivf", time.time()
                p = subprocess.Popen([getattr(a, who), "-i", f"{a.clips}/{clip}.y4m", "-n", str(a.frames), "-b", out, "--preset", "5",
                                      "--crf", "170", "--lp", "4"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     env=dict(os.environ, AV2_AB=ab))
                _, st, use = os.wait4(p.pid, 0)
                p.returncode = st
                t[who].append((use.ru_utime + use.ru_stime, time.time() - t0))
                md5.setdefault(who, set()).add(hashlib.md5(open(out, "rb").read()).hexdigest() if not st else f"exit {st}")
        cpu = {w: min(x[0] for x in t[w]) for w in t}
        wall = {w: min(x[1] for x in t[w]) for w in t}
        same = md5["old"] == md5["new"] and len(md5["old"]) == 1
        res.append(dict(clip=clip, label=label, times=t, same=same))
        print(f"{clip:26s} {label:6s} cpu {cpu['old']:7.2f} -> {cpu['new']:7.2f} s ({cpu['old'] / cpu['new']:.2f}x)  "
              f"wall {wall['old']:6.2f} -> {wall['new']:6.2f} ({wall['old'] / wall['new']:.2f}x)  "
              f"{'same output' if same else 'OUTPUT DIFFERS ' + str(md5)}", flush=True)
        json.dump(res, open(a.out, "w"))
