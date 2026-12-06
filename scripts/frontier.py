#!/usr/bin/env python3
"""MetalAV1 speed-vs-BD-rate Pareto frontier harness.

For every encoder configuration it:
  1. encodes the clip at several CRFs, timing the WHOLE job by wall clock
     (process start -> final bitstream on disk, including chunk concat for VOD runs),
  2. decodes every bitstream with the standalone `dav1d` CLI (independent decoder,
     must exit 0 and produce exactly the source frame count),
  3. measures PSNR (Y and 4:2:0 average), SSIM and XPSNR against the source with
     ffmpeg forced onto libdav1d,
  4. computes BD-rate (PSNR-Y, PSNR-avg, SSIM-dB, XPSNR-Y) versus an anchor config.

The win condition is "fps at equal BD-rate": a config only beats another if it is
faster at the same or better BD-rate. Single-CRF fps comparisons are not reported
as speedups.

Config syntax (repeatable --config):
    NAME=svt:P<preset>[:gpu=0|1][:env=KEY=VAL,KEY=VAL]
    NAME=vod:P<preset>:w<workers>:lp<lp>[:align=<frames>][:gpu=0|1][:env=...]

Example:
    python3 scripts/frontier.py -i build/test_clips/real_park_joy_1080p.y4m \
        --config svt_p4=svt:P4 --config svt_p12=svt:P12 \
        --config vod_p12=vod:P12:w4:lp3:align=64 --anchor svt_p4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))

from bench_e2e import bd_rate  # noqa: E402
import metalav1_vod as vod  # noqa: E402


# --------------------------------------------------------------------------- configs

def parse_config(spec: str) -> dict:
    if "=" not in spec:
        raise SystemExit(f"bad --config {spec!r}: expected NAME=kind:...")
    name, rest = spec.split("=", 1)
    parts = rest.split(":")
    kind = parts[0]
    if kind not in ("svt", "vod"):
        raise SystemExit(f"bad --config {spec!r}: kind must be svt or vod")
    cfg = {"name": name, "kind": kind, "preset": None, "workers": 1, "lp": 0,
           "align": 0, "gpu": 0, "env": {}, "extra": []}
    for p in parts[1:]:
        if re.fullmatch(r"P-?\d+", p):
            cfg["preset"] = int(p[1:])
        elif re.fullmatch(r"w\d+", p):
            cfg["workers"] = int(p[1:])
        elif re.fullmatch(r"lp\d+", p):
            cfg["lp"] = int(p[2:])
        elif p.startswith("align="):
            cfg["align"] = int(p.split("=", 1)[1])
        elif p.startswith("gpu="):
            cfg["gpu"] = int(p.split("=", 1)[1])
        elif p.startswith("env="):
            for kv in p.split("=", 1)[1].split(","):
                k, v = kv.split("=", 1)
                cfg["env"][k] = v
        elif p.startswith("arg="):
            cfg["extra"] += p.split("=", 1)[1].split()
        else:
            raise SystemExit(f"bad --config token {p!r} in {spec!r}")
    if cfg["preset"] is None:
        raise SystemExit(f"bad --config {spec!r}: missing P<preset>")
    return cfg


# --------------------------------------------------------------------------- encode

def encode_single(enc: Path, clip: Path, out: Path, cfg: dict, crf: int) -> dict:
    env = os.environ.copy()
    env["METALAV1_GPU"] = str(cfg["gpu"])
    env["METALAV1_QOS"] = env.get("METALAV1_QOS", str(cfg["gpu"]))
    env["METALAV1_STATS"] = "0"
    env.update(cfg["env"])
    cmd = [str(enc), "-i", str(clip), "-b", str(out), "--preset", str(cfg["preset"]),
           "--crf", str(crf), "--progress", "0"]
    if cfg["lp"]:
        cmd += ["--lp", str(cfg["lp"])]
    cmd += cfg["extra"]
    t0 = time.perf_counter()
    proc = subprocess.run(["/usr/bin/time", "-p"] + cmd, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"encode failed ({cfg['name']} crf{crf}): {proc.stderr[-2000:]}")
    m_user = re.search(r"^user\s+([0-9.]+)", proc.stderr, re.M)
    m_sys = re.search(r"^sys\s+([0-9.]+)", proc.stderr, re.M)
    cpu_s = (float(m_user.group(1)) if m_user else 0.0) + (float(m_sys.group(1)) if m_sys else 0.0)
    return {"wall_s": wall, "cpu_s": cpu_s}


def encode_vod(enc: Path, clip: Path, out: Path, cfg: dict, crf: int) -> dict:
    """Chunked multi-instance encode via tools/metalav1_vod.py (timed end to end incl. concat)."""
    cmd = [sys.executable, str(ROOT / "tools" / "metalav1_vod.py"),
           "-i", str(clip), "-o", str(out), "--enc", str(enc),
           "--preset", str(cfg["preset"]), "--crf", str(crf),
           "--workers", str(cfg["workers"]), "--lp", str(cfg["lp"] or 1),
           "--gpu", str(cfg["gpu"]), "--qos", str(cfg["gpu"]),
           "--align", str(cfg["align"])]
    env = os.environ.copy()
    env.update(cfg["env"])
    t0 = time.perf_counter()
    proc = subprocess.run(["/usr/bin/time", "-p"] + cmd, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"vod encode failed ({cfg['name']} crf{crf}): {proc.stdout}{proc.stderr[-2000:]}")
    m_user = re.search(r"^user\s+([0-9.]+)", proc.stderr, re.M)
    m_sys = re.search(r"^sys\s+([0-9.]+)", proc.stderr, re.M)
    cpu_s = (float(m_user.group(1)) if m_user else 0.0) + (float(m_sys.group(1)) if m_sys else 0.0)
    return {"wall_s": wall, "cpu_s": cpu_s}


# --------------------------------------------------------------------------- verify / measure

def dav1d_verify(ivf: Path, expect_frames: int) -> tuple[bool, int, str]:
    proc = subprocess.run(["dav1d", "-q", "-i", str(ivf), "-o", "/dev/null", "--muxer", "null"],
                          capture_output=True, text=True)
    # Count frames independently with ffprobe on the libdav1d decoder.
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-c:v", "libdav1d", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(ivf)],
        capture_output=True, text=True)
    try:
        n = int(probe.stdout.strip().split(",")[0])
    except ValueError:
        n = -1
    ok = proc.returncode == 0 and n == expect_frames
    return ok, n, (proc.stderr.strip() + probe.stderr.strip())[-500:]


def measure_quality(ivf: Path, ref: Path) -> dict:
    graph = ("[0:v]split=3[d0][d1][d2];[1:v]split=3[r0][r1][r2];"
             "[d0][r0]psnr;[d1][r1]ssim;[d2][r2]xpsnr")
    q = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-c:v", "libdav1d", "-i", str(ivf), "-i", str(ref),
         "-filter_complex", graph, "-f", "null", "-"],
        capture_output=True, text=True)
    out = q.stderr
    m_psnr = re.search(r"PSNR\s+y:([0-9.]+)\s+u:([0-9.]+)\s+v:([0-9.]+)\s+average:([0-9.]+)", out)
    m_ssim = re.search(r"SSIM\s+Y:([0-9.]+).*?All:([0-9.]+)", out)
    m_xpsnr = re.search(r"XPSNR\s+y:\s*([0-9.]+)", out)
    if not m_psnr:
        raise RuntimeError(f"quality measurement failed for {ivf}: {out[-1500:]}")
    ssim_all = float(m_ssim.group(2)) if m_ssim else 0.0
    return {
        "psnr_y": float(m_psnr.group(1)),
        "psnr_avg": float(m_psnr.group(4)),
        "ssim_all": ssim_all,
        "ssim_db": -10.0 * math.log10(max(1e-12, 1.0 - ssim_all)),
        "xpsnr_y": float(m_xpsnr.group(1)) if m_xpsnr else float("nan"),
    }


# --------------------------------------------------------------------------- main

def machine_info() -> dict:
    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    return {
        "cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "ncpu": sh(["sysctl", "-n", "hw.ncpu"]),
        "perflevels": sh(["sysctl", "-n", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu"]).split(),
        "os": platform.mac_ver()[0],
        "commit": sh(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"]) or "uncommitted",
        "dav1d": sh(["dav1d", "--version"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("--enc", default=str(ROOT / "build/metalav1-pgo/bin/metalav1_enc"))
    ap.add_argument("--config", action="append", required=True)
    ap.add_argument("--anchor", required=True, help="config NAME used as BD-rate anchor")
    ap.add_argument("--crfs", default="24,30,36,42")
    ap.add_argument("--repeats", type=int, default=1, help="timing repeats per CRF (median wall)")
    ap.add_argument("--json", default=str(ROOT / "build/frontier.json"))
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--frontier-prefix", default="svt_",
                    help="configs with this name prefix form the reference speed/BD curve for the "
                         "equal-quality speedup column")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 1),
                    help="parallel decode-verify/quality jobs (after all timed encodes finish)")
    args = ap.parse_args()

    clip = Path(args.input).resolve()
    enc = Path(args.enc).resolve()
    crfs = [int(c) for c in args.crfs.split(",")]
    cfgs = [parse_config(s) for s in args.config]
    if args.anchor not in {c["name"] for c in cfgs}:
        raise SystemExit("--anchor must name one of the --config entries")

    _, _, _, nframes = vod.parse_y4m_layout(clip)
    hdr = open(clip, "rb").readline().decode("ascii", "replace")
    fnum, fden = map(int, re.search(r"\bF(\d+):(\d+)", hdr).groups())
    fps_src = fnum / fden

    work = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="metalav1_frontier_"))
    work.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    print(f"clip={clip.name} frames={nframes} fps={fps_src:g} crfs={crfs} repeats={args.repeats} "
          f"quality_jobs={args.jobs}", flush=True)

    # Phase 1: timed encodes, strictly one at a time (nothing else running) so timings stay clean.
    jobs = []
    t_phase = time.perf_counter()
    for cfg in cfgs:
        for crf in crfs:
            out = work / f"{cfg['name']}_crf{crf}.ivf"
            fn = encode_vod if cfg["kind"] == "vod" else encode_single
            runs = [fn(enc, clip, out, cfg, crf) for _ in range(args.repeats)]
            wall = statistics.median(r["wall_s"] for r in runs)
            cpu_s = statistics.median(r["cpu_s"] for r in runs)
            jobs.append((cfg, crf, out, wall, cpu_s))
            print(f"  encoded {cfg['name']:<18} crf{crf:<3} {nframes / wall:7.2f} fps  cores {cpu_s / wall:.1f}",
                  flush=True)
    print(f"phase 1 (timed encodes) {time.perf_counter() - t_phase:.0f}s; "
          f"phase 2: decode-verify + quality on {args.jobs} parallel jobs", flush=True)

    # Phase 2: dav1d verification + PSNR/SSIM/XPSNR, in parallel (no timing taken here).
    def measure(job):
        cfg, crf, out, wall, cpu_s = job
        ok, ndec, err = dav1d_verify(out, nframes)
        q = measure_quality(out, clip)
        size = out.stat().st_size
        kbps = size * 8 / 1000 / (nframes / fps_src)
        pt = {"crf": crf, "wall_s": wall, "fps": nframes / wall, "cpu_s": cpu_s,
              "cores_busy": cpu_s / wall, "bytes": size, "kbps": kbps,
              "dav1d_ok": ok, "decoded_frames": ndec, **q}
        if not ok:
            pt["dav1d_err"] = err
        return cfg["name"], pt

    t_phase = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        measured = list(ex.map(measure, jobs))
    for cfg in cfgs:
        results[cfg["name"]] = {"config": cfg,
                                "points": sorted((pt for n, pt in measured if n == cfg["name"]),
                                                 key=lambda p: p["crf"])}
        for pt in results[cfg["name"]]["points"]:
            print(f"  {cfg['name']:<18} crf{pt['crf']:<3} {pt['fps']:7.2f} fps  {pt['kbps']:9.1f} kbps  "
                  f"PSNR-Y {pt['psnr_y']:.3f}  XPSNR {pt['xpsnr_y']:.3f}  cores {pt['cores_busy']:.1f}  "
                  f"dav1d {'PASS' if pt['dav1d_ok'] else 'FAIL'}")
    print(f"phase 2 {time.perf_counter() - t_phase:.0f}s", flush=True)

    anchor = results[args.anchor]["points"]

    def bd(points, key):
        try:
            return bd_rate([p["kbps"] for p in anchor], [p[key] for p in anchor],
                           [p["kbps"] for p in points], [p[key] for p in points])
        except Exception:
            return float("nan")

    anchor_fps = statistics.median(p["fps"] for p in anchor)
    rows = []
    for name, r in results.items():
        pts = r["points"]
        fps_med = statistics.median(p["fps"] for p in pts)
        row = {
            "name": name,
            "fps_median": fps_med,
            "speed_vs_anchor": fps_med / anchor_fps,
            "cores_busy_median": statistics.median(p["cores_busy"] for p in pts),
            "bd_psnr_y": bd(pts, "psnr_y"),
            "bd_psnr_avg": bd(pts, "psnr_avg"),
            "bd_ssim_db": bd(pts, "ssim_db"),
            "bd_xpsnr_y": bd(pts, "xpsnr_y"),
            "dav1d_all_pass": all(p["dav1d_ok"] for p in pts),
        }
        r["summary"] = row
        rows.append(row)

    # Pareto frontier on (fps up, BD PSNR-Y down)
    for row in rows:
        row["pareto"] = not any(
            o is not row and o["fps_median"] >= row["fps_median"] and o["bd_psnr_y"] <= row["bd_psnr_y"]
            and (o["fps_median"] > row["fps_median"] or o["bd_psnr_y"] < row["bd_psnr_y"])
            for o in rows)

    # Equal-quality speedup: fps / reference fps interpolated (log-fps, piecewise linear in BD PSNR-Y)
    # along the reference curve at the same BD-rate. Outside the curve's BD range -> None.
    ref = sorted(((r["bd_psnr_y"], math.log(r["fps_median"])) for r in rows
                  if r["name"].startswith(args.frontier_prefix) and not math.isnan(r["bd_psnr_y"])))
    for row in rows:
        row["eq_quality_speedup"] = None
        if row["name"].startswith(args.frontier_prefix) or len(ref) < 2 or math.isnan(row["bd_psnr_y"]):
            continue
        bd = row["bd_psnr_y"]
        for (b0, l0), (b1, l1) in zip(ref, ref[1:]):
            if b0 <= bd <= b1 and b1 > b0:
                ref_fps = math.exp(l0 + (l1 - l0) * (bd - b0) / (b1 - b0))
                row["eq_quality_speedup"] = row["fps_median"] / ref_fps
                break

    print(f"\nAnchor: {args.anchor} | wall-clock fps = frames / (process start -> bitstream on disk)\n")
    print("| Config | fps (median of CRFs) | Speed vs anchor | Cores busy | BD PSNR-Y | BD PSNR-avg | "
          "BD SSIM-dB | BD XPSNR-Y | dav1d | Pareto | Equal-quality speedup |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|")
    for row in sorted(rows, key=lambda x: x["fps_median"]):
        print(f"| {row['name']} | {row['fps_median']:.2f} | {row['speed_vs_anchor']:.2f}x | "
              f"{row['cores_busy_median']:.1f} | {row['bd_psnr_y']:+.2f}% | {row['bd_psnr_avg']:+.2f}% | "
              f"{row['bd_ssim_db']:+.2f}% | {row['bd_xpsnr_y']:+.2f}% | "
              f"{'PASS' if row['dav1d_all_pass'] else 'FAIL'} | {'yes' if row['pareto'] else ''} | "
              f"{'%.3fx' % row['eq_quality_speedup'] if row['eq_quality_speedup'] else ''} |")

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps({
        "machine": machine_info(), "clip": str(clip), "frames": nframes, "crfs": crfs,
        "anchor": args.anchor, "encoder": str(enc), "results": results}, indent=2))
    print(f"\nSaved {args.json} (bitstreams in {work})")
    return 0 if all(r["dav1d_all_pass"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
