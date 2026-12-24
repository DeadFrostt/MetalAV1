#!/usr/bin/env python3
"""Rate-distortion runs of nvc_test.py over the sweep clips, scored with the vmaf tool. Resumable: one JSON per point."""
import argparse, json, math, os, subprocess, sys
ap = argparse.ArgumentParser(); ap.add_argument("--clips", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--names", nargs="+", required=True); ap.add_argument("--models", nargs="+", default=["hts", "htl"])
ap.add_argument("--qps", nargs="+", type=int, default=[32, 42, 52, 63]); ap.add_argument("--rest", nargs=argparse.REMAINDER, default=[])
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); here = os.path.dirname(os.path.abspath(__file__))
for c in a.names:
    src = f"{a.clips}/{c}.y4m"; ref = f"{a.out}/ref.y4m"
    with open(src, "rb") as f, open(ref, "wb") as o:
        o.write(f.readline())
        for _ in range(129): o.write(f.read(6 + 1920*1080*3//2))
    for m in a.models:
        for q in a.qps:
            js = f"{a.out}/{c}_{m}_{q}.json"; dec = f"{a.out}/dec.y4m"; vj = f"{a.out}/v.json"
            if os.path.exists(js): continue
            r = subprocess.run([sys.executable, f"{here}/nvc_test.py", "rd", "--clip", src, "--model", m, "--qp", str(q), "--out", dec] + a.rest,
                               stdout=subprocess.PIPE, text=True, check=True)
            d = json.loads(r.stdout.strip().splitlines()[-1])
            subprocess.run(["vmaf", "-r", ref, "-d", dec, "--threads", "6", "--json", "-o", vj, "-q", "--model", "version=vmaf_v0.6.1:name=vmaf",
                            "--model", "version=vmaf_v0.6.1neg:name=neg", "--feature", "psnr", "--feature", "float_ssim", "--feature",
                            "float_ms_ssim", "--feature", "psnr_hvs"], check=True)
            v = json.load(open(vj)); assert len(v["frames"]) == 129; k = {x: y["mean"] for x, y in v["pooled_metrics"].items()}
            db = lambda x: -10*math.log10(max(1 - x, 1e-9))
            d.update(psnr=k["psnr_y"], cb=k["psnr_cb"], cr=k["psnr_cr"], ssim=db(k["float_ssim"]), msssim=db(k["float_ms_ssim"]), hvs=k["psnr_hvs"], neg=k["neg"], vmaf=k["vmaf"])
            json.dump(d, open(js, "w")); print(c, m, q, d["bytes"], round(d["psnr"], 2), round(d["neg"], 2), d["sec"], flush=True)
