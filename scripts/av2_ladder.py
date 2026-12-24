#!/usr/bin/env python3
"""SVT-AV2 presets against SVT-AV1 presets: size at equal quality and CPU time, same clips and metrics as perceptual_sweep.py.

Every AV2 file is decoded with avmdec, the AV2 reference decoder; the encoder's own reconstruction must match it exactly.
Settings that crash, time out or do not decode are reported and skipped, so unfinished presets can be tried safely.
"""
import argparse, json, math, os, subprocess, time
import perceptual_sweep as ps

ap = argparse.ArgumentParser()
for n in ("av1", "av2", "avmdec", "out", "clips"):
    ap.add_argument("--" + n, required=True)
ap.add_argument("--only", nargs="*", default=ps.CLIPS)
ap.add_argument("--av1-presets", nargs="*", default=["4", "6", "8", "10"])
ap.add_argument("--av2-presets", nargs="*", default=[str(i) for i in range(12, 2, -1)])
ap.add_argument("--av2-args", default="", help="extra options for SVT-AV2")
ap.add_argument("--qindex", nargs="*", type=int, default=[110, 140, 170, 200])
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--timeout", type=int, default=900)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
os.makedirs(args.clips, exist_ok=True)
quiet = ps.quiet


def quiet_av2(cmd, **kw):
    if cmd[0] == "dav1d" and "_av2" in cmd[2]:
        cmd = [args.avmdec, "-o", cmd[4], cmd[2]]
    return quiet(cmd, **kw)


ps.quiet = quiet_av2


def body_md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def point(clip, codec, preset, q):
    name = f"{clip}_{codec}m{preset}{'x' if args.av2_args and codec == 'av2' else ''}_{q}"
    js, ivf = f"{args.out}/{name}.json", f"{args.out}/{name}.ivf"
    if os.path.exists(js):
        return json.load(open(js))
    src = ps.fetch(clip, args.clips)
    cmd = [args.av1 if codec == "av1" else args.av2, "-i", src, "-b", ivf, "--preset", preset, "--crf", str(q), "--lp", "4"]
    cmd += args.av2_args.split() if codec == "av2" else []
    r = dict(clip=clip, codec=codec, preset=preset, q=q)
    t0 = time.time()
    with open(ivf + ".log", "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=log, env=dict(os.environ, METALAV1_GPU="0"))
        while True:
            pid, status, use = os.wait4(p.pid, os.WNOHANG)
            if pid:
                break
            if time.time() - t0 > args.timeout:
                p.kill()
                _, status, use = os.wait4(p.pid, 0)
                r["error"] = "timeout"
                break
            time.sleep(0.02)
        p.returncode = status
    r.update(wall=time.time() - t0, cpu=use.ru_utime + use.ru_stime, rss=use.ru_maxrss)
    if status and "error" not in r:
        r["error"] = f"exit status {status}: " + open(ivf + ".log").read()[-300:]
    if "error" not in r:
        r["bytes"] = os.path.getsize(ivf)
        try:
            r.update(ps.measure(args, src, ivf))
            if codec == "av2" and q == args.qindex[1]:  # reconstruction check, once per clip and preset
                rec, dec = ivf + ".rec", ivf + ".dec"
                quiet(cmd + ["-o", rec])
                quiet([args.avmdec, "--rawvideo", "-o", dec, ivf])
                r["recon_match"] = body_md5(rec) == body_md5(dec)
                os.remove(rec), os.remove(dec)
        except Exception as e:
            r["error"] = "decode or measure: " + str(e)[-300:]
    json.dump(r, open(js, "w"))
    for f in (ivf, ivf + ".log", ivf + ".rec", ivf + ".dec"):
        if os.path.exists(f):
            os.remove(f)
    print(name, r.get("error") or f"{r['bytes']} B psnr {r['psnr']:.2f} neg {r['neg']:.2f} cpu {r['cpu']:.1f} wall {r['wall']:.1f} "
          f"{'' if r.get('recon_match', True) else 'RECON MISMATCH'}", flush=True)
    return r


runs = [("av1", p, ps.CRFS) for p in args.av1_presets] + [("av2", p, args.qindex) for p in args.av2_presets]
res = {}
for clip in args.only:
    for codec, p, qs in runs:
        res[clip, codec, p] = [point(clip, codec, p, q) for q in qs]
    print(f"\n{clip}: size at equal quality against {runs[0][0]} m{runs[0][1]}; cpu and wall = its time / this time", flush=True)
    ref = res[clip, runs[0][0], runs[0][1]]
    for codec, p, _ in runs:
        k = res[clip, codec, p]
        if any("error" in x for x in k):
            print(f"{codec} m{p:4s} failed: " + next(x["error"] for x in k if "error" in x)[:150].replace("\n", " "))
            continue
        bd = " ".join(f"{m} {ps.bd_rate(ref, k, m):+6.1f}" for m in ("psnr", "ssim", "msssim", "hvs", "xpsnr", "neg", "vmaf"))
        s = lambda f, v: sum(x[f] for x in v)
        print(f"{codec} m{p:4s} cpu {s('cpu', ref)/s('cpu', k):6.2f}x wall {s('wall', ref)/s('wall', k):6.2f}x cores {s('cpu', k)/s('wall', k):.1f}  {bd}")
    print(flush=True)
