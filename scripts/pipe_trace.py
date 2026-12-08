#!/usr/bin/env python3
"""Summarise a METALAV1_PIPE_TRACE=1 log: where a picture's time on the reference chain goes.

  METALAV1_PIPE_TRACE=1 build/metalav1/bin/metalav1_enc ... 2>&1 | grep -a '^MAV1T' > trace.txt
  python3 scripts/pipe_trace.py trace.txt [--timeline FIRST_POC LAST_POC]

Per temporal layer (medians, ms):
  md       wall time of mode decision (first task picked up -> last superblock done)
  md_thr   thread time spent in mode decision tasks (sum over threads)
  par      md_thr / md: how many threads the picture's wavefront kept busy
  P        share of that thread time whose task ended on a P core (cpu >= --first-p-cpu)
  dlf / cdef / rest   loop filter stages (wall)
  ec       entropy coding (wall, one thread), ecP = share of pictures whose EC ended on a P core
  total    picture manager start -> packetization (the feedback that lets dependent pictures start)
Then: time-weighted number of pictures in flight / in mode decision.
"""
import argparse, collections, statistics

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("--first-p-cpu", type=int, default=None,
                help="lowest cpu number that is a P core (default: hw.perflevel1.physicalcpu, i.e. E cores come first)")
ap.add_argument("--timeline", nargs=2, type=int, metavar=("FIRST_POC", "LAST_POC"))
a = ap.parse_args()
first_p = a.first_p_cpu
if first_p is None:
    try:
        import subprocess
        first_p = int(subprocess.check_output(["sysctl", "-n", "hw.perflevel1.physicalcpu"]).decode())
    except Exception:
        first_p = 0

ev = collections.defaultdict(dict)
tl = {}
tasks = collections.defaultdict(list)
for line in open(a.trace, errors="replace"):
    p = line.split()
    if len(p) < 5 or p[0] != "MAV1T":
        continue
    pic = int(p[2])
    tl[pic] = int(p[3])
    if p[1] == "md_task" and len(p) >= 7:
        tasks[pic].append((int(p[5]) / 1000.0, int(p[4]) / 1000.0, int(p[6])))
    elif p[1] == "ec_task" and len(p) >= 7:
        ev[pic]["ec_cpu"] = int(p[6])
    elif p[1] in ("ec_begin", "md_begin"):
        ev[pic].setdefault(p[1], int(p[4]) / 1000.0)
    else:
        ev[pic][p[1]] = int(p[4]) / 1000.0

need = ("start", "md_begin", "md_end", "dlf_end", "cdef_end", "rest_end", "ec_begin", "ec_end", "pkt")
ev = {k: e for k, e in ev.items() if all(n in e for n in need)}
if not ev:
    raise SystemExit("no complete pictures in trace")
t0 = min(e["start"] for e in ev.values())
t1 = max(e["pkt"] for e in ev.values())
print(f"{len(ev)} pictures, {t1 - t0:.0f} ms from first start to last packetization "
      f"({len(ev) / (t1 - t0) * 1000:.1f} fps); P cores = cpu >= {first_p}")

by = collections.defaultdict(list)
for pic, e in ev.items():
    thr = sum(b - s for s, b, _ in tasks[pic])
    thr_p = sum(b - s for s, b, c in tasks[pic] if c >= first_p)
    by[tl[pic]].append(dict(md=e["md_end"] - e["md_begin"], md_thr=thr, p=thr_p / thr if thr else 0.0,
                            dlf=e["dlf_end"] - e["md_end"], cdef=e["cdef_end"] - e["dlf_end"],
                            rest=e["rest_end"] - e["cdef_end"], ec=e["ec_end"] - e["ec_begin"],
                            ecp=1.0 if e.get("ec_cpu", -1) >= first_p else 0.0, total=e["pkt"] - e["start"]))
print("layer  pics      md  md_thr   par     P    dlf   cdef   rest     ec   ecP   total")
for layer in sorted(by):
    r = by[layer]
    med = lambda k: statistics.median(x[k] for x in r)
    mean = lambda k: statistics.mean(x[k] for x in r)
    par = med("md_thr") / med("md") if med("md") else 0.0
    print(f"{layer:>5} {len(r):>5} {med('md'):7.1f} {med('md_thr'):7.1f} {par:5.2f} {mean('p'):5.2f} "
          f"{med('dlf'):6.1f} {med('cdef'):6.1f} {med('rest'):6.1f} {med('ec'):6.1f} {mean('ecp'):5.2f} {med('total'):7.1f}")

edges = []
for e in ev.values():
    edges += [(e["start"], 1, 0), (e["pkt"], -1, 0), (e["md_begin"], 0, 1), (e["md_end"], 0, -1)]
edges.sort()
fl = md = 0
last = edges[0][0]
acc_f = acc_m = 0.0
hist = collections.Counter()
for t, df, dm in edges:
    acc_f += fl * (t - last)
    acc_m += md * (t - last)
    hist[md] += t - last
    last = t
    fl += df
    md += dm
span = edges[-1][0] - edges[0][0]
print(f"time-weighted pictures in flight: {acc_f / span:.2f}, in mode decision: {acc_m / span:.2f}")
print("share of time with N pictures in mode decision: " +
      " ".join(f"{n}:{hist[n] / span * 100:.0f}%" for n in sorted(hist)))

if a.timeline:
    lo, hi = a.timeline
    print("\n  poc layer    start   md_end rest_end      pkt   (ms since first start, ordered by start)")
    for pic, e in sorted(ev.items(), key=lambda kv: kv[1]["start"]):
        if lo <= pic <= hi:
            print(f"{pic:5d}    L{tl[pic]} {e['start'] - t0:8.1f} {e['md_end'] - t0:8.1f} "
                  f"{e['rest_end'] - t0:8.1f} {e['pkt'] - t0:8.1f}")
