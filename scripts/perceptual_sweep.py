#!/usr/bin/env python3
"""Compare encoder settings with a reference on several quality metrics (BD-rate, negative = smaller files).

  python3 scripts/perceptual_sweep.py --encoder build/metalav1/bin/metalav1_enc --out build/sweep [--stage 1]

Needs `vmaf` (libvmaf command line tool), `dav1d` and an ffmpeg with the xpsnr filter on PATH. Missing clips are
downloaded from media.xiph.org (first 130 frames, about 400 MB each). Results are cached in <out>/*.json, so an
interrupted run continues where it stopped. The first setting of a stage is the reference. CPU is user + system
time; it is only meaningful between settings run on the same machine.
"""
import argparse, concurrent.futures as cf, json, math, os, re, subprocess, threading

CLIPS = ["park_joy_1080p50", "crowd_run_1080p50", "pedestrian_area_1080p25", "snow_mnt_1080p", "red_kayak_1080p",
         "touchdown_pass_1080p"]
URL = "https://media.xiph.org/video/derf/y4m/"
FRAMES, FRAME_BYTES = 130, 6 + 1920 * 1080 * 3 // 2
CRFS = [34, 42, 50, 58]
METRICS = ["psnr", "ssim", "msssim", "hvs", "xpsnr", "neg", "vmaf"]
VB = "--enable-variance-boost 1 --variance-boost-strength "
LAM, LEAF = "--lambda-scale-factors ", "102,90,102,102,102,102,102"
STAGES = {
    "smoke": {"p8": "8", "p10": "10"},
    # one setting at a time, P6 against plain P4
    "1": {
        "p4": "4", "p5": "5", "p6": "6", "p7": "7",
        "p4 vb2": "4 " + VB + "2", "p4 tune0": "4 --tune 0", "p4 tune2": "4 --tune 2",
        "p6 vb1": "6 " + VB + "1", "p6 vb2": "6 " + VB + "2", "p6 vb3": "6 " + VB + "3",
        "p6 vb2 oct7": "6 " + VB + "2 --variance-octile 7", "p6 vb2 curve1": "6 " + VB + "2 --variance-boost-curve 1",
        "p6 tune0": "6 --tune 0", "p6 tune2": "6 --tune 2", "p6 tune4": "6 --tune 4",
        "p6 ac0.5": "6 --ac-bias 0.5", "p6 ac1": "6 --ac-bias 1.0",
        "p6 qm": "6 --enable-qm 1 --qm-min 0", "p6 sharp1": "6 --sharpness 1", "p6 tf1": "6 --tf-strength 1",
    },
    # rate-distortion lambda per frame type (/128), against plain P6
    "lambda": {
        "p6": "6", "p6 lam102": "6 " + LAM + "102,102,102,102,102,102,102", "p6 lam96": "6 " + LAM + "96,96,96,96,96,96,96",
        "p6 leaf90": "6 " + LAM + LEAF, "p6 ac1": "6 --ac-bias 1.0", "p6 ac1 leaf90": "6 --ac-bias 1.0 " + LAM + LEAF,
        "p4": "4", "p4 leaf90": "4 " + LAM + LEAF,
    },
}


def fetch(clip, folder):
    """First 130 frames as 8-bit 4:2:0 (some originals are 4:2:2)."""
    path = os.path.join(folder, clip + ".y4m")
    if not os.path.exists(path):
        print("downloading", clip, flush=True)
        raw, tmp = path + ".part", path + ".tmp.y4m"
        subprocess.run(["curl", "-fsS", "--retry", "5", "-r", f"0-{FRAMES * (6 + 1920 * 1080 * 2) + 400}", "-o", raw,
                        URL + clip + ".y4m"], check=True)
        quiet(["ffmpeg", "-hide_banner", "-nostdin", "-y", "-f", "yuv4mpegpipe", "-i", raw, "-frames:v", str(FRAMES),
               "-pix_fmt", "yuv420p", tmp])
        os.remove(raw)
        os.rename(tmp, path)
    with open(path, "rb") as f:
        want = len(f.readline()) + FRAMES * FRAME_BYTES
    assert os.path.getsize(path) == want, f"{path}: not {FRAMES} frames of 1080p 4:2:0"
    return path


def quiet(cmd, **kw):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stdout[-1500:]}")
    return r.stdout


encode_lock = threading.Lock()


def encode(args, src, dst, crf, opts):
    cmd = [args.encoder, "-i", src, "-b", dst, "--crf", str(crf), "--lp", "4", "--preset"] + opts.split()
    with encode_lock:
        with open(dst + ".log", "w") as log:
            p = subprocess.Popen(cmd, stdout=log, stderr=log, env=dict(os.environ, METALAV1_GPU="0"))
            _, status, use = os.wait4(p.pid, 0)
            p.returncode = status
    if status:
        raise RuntimeError(" ".join(cmd) + "\n" + open(dst + ".log").read()[-1500:])
    return use.ru_utime + use.ru_stime


def measure(args, src, ivf):
    dec, js = ivf + ".y4m", ivf + ".vmaf.json"
    try:
        quiet(["dav1d", "-i", ivf, "-o", dec])
        quiet(["vmaf", "-r", src, "-d", dec, "--threads", str(args.threads), "--json", "-o", js,
               "--model", "version=vmaf_v0.6.1:name=vmaf", "--model", "version=vmaf_v0.6.1neg:name=neg",
               "--feature", "psnr", "--feature", "float_ssim", "--feature", "float_ms_ssim", "--feature", "psnr_hvs"])
        with open(js) as f:
            d = json.load(f)
        assert len(d["frames"]) == FRAMES, (ivf, len(d["frames"]))
        m = {k: v["mean"] for k, v in d["pooled_metrics"].items()}
        x = quiet(["ffmpeg", "-hide_banner", "-nostdin", "-i", src, "-i", dec, "-lavfi",
                   "[0:v]settb=1/25,setpts=N[a];[1:v]settb=1/25,setpts=N[b];[a][b]xpsnr", "-f", "null", "-"])
        db = lambda v: -10 * math.log10(max(1 - v, 1e-9))
        return dict(psnr=m["psnr_y"], ssim=db(m["float_ssim"]), msssim=db(m["float_ms_ssim"]), hvs=m["psnr_hvs"],
                    xpsnr=float(re.search(r"XPSNR\s+y: *([\d.]+)", x)[1]), neg=m["neg"], vmaf=m["vmaf"], cb=m["psnr_cb"], cr=m["psnr_cr"])
    finally:
        for f in (dec, js):
            if os.path.exists(f):
                os.remove(f)


def fit(x, y):
    n = len(x)
    a = [[xi ** k for k in range(n)] + [yi] for xi, yi in zip(x, y)]
    for i in range(n):
        m = max(range(i, n), key=lambda r: abs(a[r][i]))
        a[i], a[m] = a[m], a[i]
        for r in range(n):
            if r != i:
                t = a[r][i] / a[i][i]
                a[r] = [u - t * w for u, w in zip(a[r], a[i])]
    return [a[i][n] / a[i][i] for i in range(n)]


def bd_rate(ref, new, metric):
    """Cubic Bjontegaard rate difference in percent."""
    q = [[p[metric] for p in k] for k in (ref, new)]
    lo, hi = max(map(min, q)), min(map(max, q))
    if hi <= lo or any(sorted(k, reverse=True) != k for k in q):
        return float("nan")
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    area = []
    for k, pts in zip(q, (ref, new)):
        c = fit([(v - mid) / half for v in k], [math.log(p["bytes"]) for p in pts])
        area.append(sum(ci * (1 - (-1) ** (i + 1)) / (i + 1) for i, ci in enumerate(c)) / 2)
    return 100 * (math.exp(area[1] - area[0]) - 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", help="folder with the source clips (default <out>/clips)")
    ap.add_argument("--stage", default="1", choices=STAGES)
    ap.add_argument("--only", nargs="*", default=CLIPS, help="clip names")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    folder = args.clips or os.path.join(args.out, "clips")
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(folder, exist_ok=True)
    src = {c: fetch(c, folder) for c in args.only}
    settings = STAGES[args.stage]
    todo = [(c, s, q) for c in args.only for s in settings for q in CRFS]
    done = [0]

    def job(key):
        clip, name, crf = key
        base = os.path.join(args.out, f"{clip}_{name.replace(' ', '_')}_{crf}")
        if os.path.exists(base + ".json"):
            with open(base + ".json") as f:
                saved = json.load(f)
            if saved["opts"] == settings[name]:
                return key, saved
        cpu = encode(args, src[clip], base + ".ivf", crf, settings[name])
        r = dict(opts=settings[name], bytes=os.path.getsize(base + ".ivf"), cpu=cpu, **measure(args, src[clip], base + ".ivf"))
        with open(base + ".tmp", "w") as f:
            json.dump(r, f)
        os.rename(base + ".tmp", base + ".json")
        os.remove(base + ".ivf"), os.remove(base + ".ivf.log")
        done[0] += 1
        if done[0] % 10 == 0:
            print(f"{done[0]} encodes measured, {len(todo)} in total", flush=True)
        return key, r

    with cf.ThreadPoolExecutor(args.jobs) as ex:
        res = dict(ex.map(job, todo))
    ref = next(iter(settings))
    print(f"\nBD-rate against {ref}: mean over {len(args.only)} clips (worst clip). cpu = {ref} CPU time / this CPU time")
    print("setting".ljust(15) + "cpu".rjust(6) + "".join(m.rjust(15) for m in METRICS))
    for s in settings:
        row, get = s.ljust(15), lambda c, n: [res[c, n, q] for q in CRFS]
        ratio = [sum(p["cpu"] for p in get(c, ref)) / sum(p["cpu"] for p in get(c, s)) for c in args.only]
        row += f"{math.exp(sum(map(math.log, ratio)) / len(ratio)):5.2f}x"
        for m in METRICS:
            v = [bd_rate(get(c, ref), get(c, s), m) for c in args.only]
            ok = [x for x in v if x == x]
            cell = f"{sum(ok) / len(ok):+.1f} ({max(ok):+.1f})" if ok else "n/a"
            row += (cell + ("!" if len(ok) < len(v) else "")).rjust(15)
        print(row)
    print('"!" = a clip was left out because its scores did not rise with file size')


if __name__ == "__main__":
    main()
