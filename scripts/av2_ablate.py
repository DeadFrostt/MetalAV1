#!/usr/bin/env python3
"""Find which SVT-AV2 speed settings are worth it: each preset decision alone, then the best ones stacked.

The encoder must be built from a source tree prepared by tools/av2/instrument.py, which also writes sites.json.
  1. the base preset at several quality levels gives a rate/quality curve per clip and metric;
  2. every live site is switched alone to each different setting on the chosen side (faster or slower);
  3. the switches are stacked in order of price (size change per CPU change), keeping one setting per site.
Size change is at equal quality, from the base curve. CPU is user + system time. Results are cached in OUT.
"""
import argparse, json, math, os, subprocess, time
import perceptual_sweep as ps

ap = argparse.ArgumentParser()
for n in ("av2", "sites", "avmdec", "out", "clips"):
    ap.add_argument("--" + n, required=True)
ap.add_argument("--base", type=int, default=5)
ap.add_argument("--direction", choices=["faster", "slower"], default="faster")
ap.add_argument("--limit", type=int, default=12, help="fastest (or slowest) preset to borrow settings from")
ap.add_argument("--only", nargs="*", default=ps.CLIPS)
ap.add_argument("--frames", type=int, default=33)
ap.add_argument("--qindex", type=int, default=170)
ap.add_argument("--curve", nargs="*", type=int, default=[140, 155, 170, 185, 200])
ap.add_argument("--start", default="", help="switches always on, SITE:PRESET,...")
ap.add_argument("--extra", nargs="*", default=[], help="only measure these combinations of switches")
ap.add_argument("--stack", type=int, default=30, help="how many stacking steps")
ap.add_argument("--threads", type=int, default=os.cpu_count())
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
plain, ps.FRAMES = ps.quiet, 130
ps.quiet = lambda cmd, **kw: plain([args.avmdec, "-o", cmd[4], cmd[2]] if cmd[0] == "dav1d" else cmd, **kw)
METRICS = ("psnr", "ssim", "neg", "vmaf")
src = {}
for c in args.only:
    full, src[c] = ps.fetch(c, args.clips), f"{args.out}/{c}_{args.frames}.y4m"
    if not os.path.exists(src[c]):
        with open(full, "rb") as f, open(src[c], "wb") as g:
            g.write(f.readline())
            for _ in range(args.frames):
                g.write(f.read(ps.FRAME_BYTES))
ps.FRAMES = args.frames


def run(clip, switches, q, hit=None):
    ab = ",".join(x for x in (args.start, switches) if x)
    name = f"{clip}_m{args.base}_{q}_{ab.replace(':', 'p').replace(',', '_') or 'base'}"
    if len(name) > 180:
        import hashlib
        name = f"{clip}_m{args.base}_{q}_h" + hashlib.md5(ab.encode()).hexdigest()
    js, ivf = f"{args.out}/{name}.json", f"{args.out}/{name}.ivf"
    if os.path.exists(js) and not hit:
        return json.load(open(js))
    env = dict(os.environ, AV2_AB=ab)
    if hit:
        env["AV2_ABHIT"] = hit
    r, t0 = dict(clip=clip, base=args.base, switches=ab, q=q), time.time()
    with open(ivf + ".log", "w") as log:
        p = subprocess.Popen([args.av2, "-i", src[clip], "-b", ivf, "--preset", str(args.base), "--crf", str(q), "--lp", "4"],
                             stdout=log, stderr=log, env=env)
        while True:
            pid, status, use = os.wait4(p.pid, os.WNOHANG)
            if pid:
                break
            if time.time() - t0 > 600:
                p.kill()
            time.sleep(0.01)
        p.returncode = status
    r.update(wall=time.time() - t0, cpu=use.ru_utime + use.ru_stime)
    try:
        if status:
            raise RuntimeError(f"exit status {status}: " + open(ivf + ".log").read()[-200:])
        r["bytes"] = os.path.getsize(ivf)
        r["md5"] = __import__("hashlib").md5(open(ivf, "rb").read()).hexdigest()
        r.update(ps.measure(args, src[clip], ivf))
    except Exception as e:
        r["error"] = str(e)[-300:]
    for f in (ivf, ivf + ".log"):
        if os.path.exists(f):
            os.remove(f)
    json.dump(r, open(js, "w"))
    return r


curve, hits = {}, set()
for c in args.only:
    curve[c] = sorted((run(c, "", q) for q in args.curve), key=lambda r: r["bytes"])
    run(c, "", args.qindex, hit=f"{args.out}/hit")
    hits |= {int(x) for x in open(f"{args.out}/hit")}


def rate_at(c, metric, v):
    """log size of the base at this quality, by linear interpolation (extended at the ends)"""
    k = curve[c]
    i = next((i for i in range(1, len(k)) if k[i][metric] >= v), len(k) - 1)
    a, b = k[i - 1], k[i]
    t = (v - a[metric]) / (b[metric] - a[metric])
    return math.log(a["bytes"]) + t * (math.log(b["bytes"]) - math.log(a["bytes"]))


def score(switches):
    rs = [run(c, switches, args.qindex) for c in args.only]
    if err := next((r for r in rs if "error" in r), None):
        return dict(error=err["error"])
    ref = [run(c, "", args.qindex) for c in args.only]
    n = len(rs)
    s = {m: 100 * (math.exp(sum(math.log(r["bytes"]) - rate_at(c, m, r[m]) for c, r in zip(args.only, rs)) / n) - 1) for m in METRICS}
    s["cpu"] = math.exp(sum(math.log(r["cpu"] / b["cpu"]) for r, b in zip(rs, ref)) / n)
    s["same"] = all(r["md5"] == b["md5"] for r, b in zip(rs, ref))
    s["cost"] = (s["psnr"] + s["ssim"] + s["neg"]) / 3
    return s


def show(label, s):
    print(f"{label:58s} " + (("ERROR " + s["error"].replace("\n", " ")[-120:]) if "error" in s else
          f"cpu {100 * s['cpu'] - 100:+6.1f}%  size: psnr {s['psnr']:+6.2f} ssim {s['ssim']:+6.2f} neg {s['neg']:+6.2f} vmaf {s['vmaf']:+6.2f}"
          + ("  (same output)" if s["same"] else "")), flush=True)


print("curve:", {c: [(r["q"], r["bytes"], round(r["psnr"], 2), round(r["cpu"], 1)) for r in curve[c]] for c in args.only}, flush=True)
if args.extra:
    for x in args.extra:
        show(x, score(x))
    raise SystemExit
sites, single = {s["id"]: s for s in json.load(open(args.sites))}, []
fast = args.direction == "faster"
for i in sorted(hits):
    s = sites[i]
    edges = [e for e in s["edges"] if (args.base < e <= args.limit if fast else args.limit < e <= args.base)]
    for e in edges:
        p = e if fast else e - 1
        r = score(f"{i}:{p}")
        show(f"{i}:{p} {s['func'][-30:]} {s['sets'][-20:]}", r)
        if "error" not in r and not r["same"]:
            single.append((f"{i}:{p}", r))


def price(x):
    r = x[1]
    if fast:  # size paid per halving of CPU; free or better first
        d = -math.log2(r["cpu"])
        return (0, r["cost"]) if r["cost"] <= 0 and d > 0 else (1, r["cost"] / d) if d > 0.004 else (2, r["cost"])
    d = math.log2(r["cpu"])
    return (0, -r["cost"]) if d <= 0 and r["cost"] < 0 else (1, d / -r["cost"]) if r["cost"] < 0 else (2, 0)


print("\nstacked, best price first", flush=True)
stack, single = {}, sorted(single, key=price)
for sw, r in single[:]:
    if price((sw, r))[0] == 2 or len(stack) >= args.stack:
        continue
    i, p = sw.split(":")
    if i in stack and (int(p) <= int(stack[i]) if fast else int(p) >= int(stack[i])):
        continue
    stack[i] = p
    cur = ",".join(f"{a}:{b}" for a, b in stack.items())
    show("+" + sw, score(cur))
print("final", cur if single else "")
