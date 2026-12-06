#!/usr/bin/env python3
"""Reproducible end-to-end AV1 encoding benchmark + dav1d compliance + PSNR/SSIM/BD-rate evaluator."""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path


def run_encode(enc_bin: Path, clip: Path, out_ivf: Path, preset: int, crf: int,
               use_gpu: bool, extra_env: dict | None = None) -> dict:
    env = os.environ.copy()
    env["METALAV1_GPU"] = "1" if use_gpu else "0"
    env["METALAV1_STATS"] = "1" if use_gpu else "0"
    if extra_env:
        env.update(extra_env)

    cmd = [
        "/usr/bin/time", "-l",
        str(enc_bin),
        "-i", str(clip),
        "-b", str(out_ivf),
        "--preset", str(preset),
        "--crf", str(crf),
        "--progress", "0",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    combined = proc.stdout + "\n" + proc.stderr

    def find_float(pat: str, default: float = 0.0) -> float:
        m = re.search(pat, combined)
        return float(m.group(1)) if m else default

    fps = find_float(r"Average Speed:\s+([0-9.]+)\s+fps")
    wall_s = find_float(r"([0-9.]+)\s+real")
    user_s = find_float(r"([0-9.]+)\s+user")
    sys_s = find_float(r"([0-9.]+)\s+sys")
    rss_b = find_float(r"(\d+)\s+maximum resident set size")
    bitrate_kbps = find_float(r"([0-9.]+)\s+kbps")
    gpu_kern_ms = find_float(r"avg_gpu_kernel=([0-9.]+)\s+ms")
    cpu_wait_ms = find_float(r"avg_cpu_wait=([0-9.]+)\s+ms")
    cache_hit = find_float(r"plane_cache_hit=([0-9.]+)%")

    return {
        "fps": fps,
        "wall_s": wall_s,
        "user_s": user_s,
        "sys_s": sys_s,
        "peak_rss_mib": rss_b / (1024.0 * 1024.0),
        "bytes": out_ivf.stat().st_size if out_ivf.exists() else 0,
        "bitrate_kbps": bitrate_kbps,
        "gpu_kern_ms": gpu_kern_ms,
        "cpu_wait_ms": cpu_wait_ms,
        "plane_cache_hit_pct": cache_hit,
    }


def verify_and_measure_quality(ivf: Path, ref_y4m: Path) -> dict:
    # 1. Independent dav1d decode compliance check
    dec = subprocess.run(
        ["ffmpeg", "-v", "error", "-c:v", "libdav1d", "-i", str(ivf), "-f", "null", "-"],
        capture_output=True, text=True
    )
    decode_ok = (dec.returncode == 0 and dec.stderr.strip() == "")

    # 2. PSNR & SSIM against source
    q = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(ivf), "-i", str(ref_y4m),
         "-lavfi", "ssim;[0:v][1:v]psnr", "-f", "null", "-"],
        capture_output=True, text=True, check=True
    )
    out = q.stderr
    m_psnr = re.search(r"PSNR\s+y:([0-9.]+)\s+u:([0-9.]+)\s+v:([0-9.]+)\s+average:([0-9.]+)", out)
    m_ssim = re.search(r"SSIM\s+Y:([0-9.]+).*?All:([0-9.]+)", out)
    return {
        "dav1d_ok": decode_ok,
        "psnr_y": float(m_psnr.group(1)) if m_psnr else 0.0,
        "psnr_avg": float(m_psnr.group(4)) if m_psnr else 0.0,
        "ssim_y": float(m_ssim.group(1)) if m_ssim else 0.0,
        "ssim_all": float(m_ssim.group(2)) if m_ssim else 0.0,
    }


def _solve_linear(a, b):
    """Gaussian elimination with partial pivoting (pure Python)."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        d = m[col][col]
        if abs(d) < 1e-15:
            return [0.0] * n
        for r in range(col + 1, n):
            f = m[r][col] / d
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / m[i][i]
    return x


def _polyfit3(xs, ys):
    """Fit degree-3 polynomial c0 + c1*x + c2*x^2 + c3*x^3 via normal equations."""
    k = 4
    ata = [[sum((x ** (i + j)) for x in xs) for j in range(k)] for i in range(k)]
    atb = [sum((x ** i) * y for x, y in zip(xs, ys)) for i in range(k)]
    return _solve_linear(ata, atb)


def _polyint_eval(coeffs, x):
    return sum(c * (x ** (i + 1)) / (i + 1) for i, c in enumerate(coeffs))


def bd_rate(r1, q1, r2, q2) -> float:
    """Bjontegaard Delta Rate (%) via cubic polynomial integration (negative = better efficiency)."""
    lr1 = [math.log(r) for r in r1]
    lr2 = [math.log(r) for r in r2]
    p1 = _polyfit3(q1, lr1)
    p2 = _polyfit3(q2, lr2)
    lo = max(min(q1), min(q2))
    hi = min(max(q1), max(q2))
    if hi <= lo:
        return float("nan")
    int1 = _polyint_eval(p1, hi) - _polyint_eval(p1, lo)
    int2 = _polyint_eval(p2, hi) - _polyint_eval(p2, lo)
    avg_diff = (int2 - int1) / (hi - lo)
    return (math.exp(avg_diff) - 1.0) * 100.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", default="build/metalav1/bin/metalav1_enc")
    ap.add_argument("--out-dir", default="build/test_clips")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--json", default="build/metalav1/e2e_results.json")
    args = ap.parse_args()

    enc = Path(args.enc)
    out_dir = Path(args.out_dir)

    cases = [
        ("1080p Motion 8-bit P2", out_dir / "motion_1080p_8bit.y4m", 2, 30),
        ("1080p Motion 8-bit P3", out_dir / "motion_1080p_8bit.y4m", 3, 30),
        ("1080p Motion 8-bit P4", out_dir / "motion_1080p_8bit.y4m", 4, 30),
        ("1080p Motion 8-bit P6", out_dir / "motion_1080p_8bit.y4m", 6, 30),
        ("1080p Synth 10-bit P6", out_dir / "synth_1080p_10bit.y4m", 6, 30),
        ("4K Synth 8-bit P4",     out_dir / "synth_4k_8bit.y4m",     4, 30),
        ("4K Synth 8-bit P6",     out_dir / "synth_4k_8bit.y4m",     6, 30),
    ]

    results = []
    print(f"MetalAV1 End-to-End Benchmark (repeats={args.repeats}, median reported)\n")
    print("| Case | CPU FPS | GPU FPS | Speedup | CPU User (s) | GPU User (s) | GPU Kern (ms) | ΔPSNR (dB) | ΔSSIM | ΔBitrate | dav1d |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

    for name, clip, preset, crf in cases:
        if not clip.exists():
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        cpu_ivf = out_dir / f"bench_cpu_{slug}.ivf"
        gpu_ivf = out_dir / f"bench_gpu_{slug}.ivf"

        cpu_runs = [run_encode(enc, clip, cpu_ivf, preset, crf, False) for _ in range(args.repeats)]
        gpu_runs = [run_encode(enc, clip, gpu_ivf, preset, crf, True) for _ in range(args.repeats)]

        cpu_fps = statistics.median(r["fps"] for r in cpu_runs)
        gpu_fps = statistics.median(r["fps"] for r in gpu_runs)
        cpu_user = statistics.median(r["user_s"] for r in cpu_runs)
        gpu_user = statistics.median(r["user_s"] for r in gpu_runs)
        gpu_kern = statistics.median(r["gpu_kern_ms"] for r in gpu_runs)
        cpu_rss = statistics.median(r["peak_rss_mib"] for r in cpu_runs)
        gpu_rss = statistics.median(r["peak_rss_mib"] for r in gpu_runs)

        q_cpu = verify_and_measure_quality(cpu_ivf, clip)
        q_gpu = verify_and_measure_quality(gpu_ivf, clip)

        spd = gpu_fps / cpu_fps if cpu_fps > 0 else 0.0
        d_psnr = q_gpu["psnr_avg"] - q_cpu["psnr_avg"]
        d_ssim = q_gpu["ssim_all"] - q_cpu["ssim_all"]
        b_cpu = cpu_runs[-1]["bitrate_kbps"]
        b_gpu = gpu_runs[-1]["bitrate_kbps"]
        d_br = ((b_gpu - b_cpu) / b_cpu * 100.0) if b_cpu > 0 else 0.0

        print(f"| {name} | {cpu_fps:.2f} | {gpu_fps:.2f} | **{spd:.2f}x** | "
              f"{cpu_user:.2f} | {gpu_user:.2f} | {gpu_kern:.2f} | "
              f"{d_psnr:+.3f} | {d_ssim:+.5f} | {d_br:+.2f}% | {'PASS' if q_gpu['dav1d_ok'] else 'FAIL'} |")

        results.append({
            "name": name, "preset": preset, "crf": crf,
            "cpu_fps_median": cpu_fps, "gpu_fps_median": gpu_fps, "speedup": spd,
            "cpu_fps_runs": [r["fps"] for r in cpu_runs],
            "gpu_fps_runs": [r["fps"] for r in gpu_runs],
            "cpu_user_s": cpu_user, "gpu_user_s": gpu_user,
            "gpu_kern_ms": gpu_kern,
            "cpu_rss_mib": cpu_rss, "gpu_rss_mib": gpu_rss,
            "cpu_bitrate_kbps": b_cpu, "gpu_bitrate_kbps": b_gpu, "delta_bitrate_pct": d_br,
            "cpu_quality": q_cpu, "gpu_quality": q_gpu,
        })

    # Optional 4-point RD curve (CRF 24, 30, 36, 42) on 1080p Motion P4 for BD-rate
    rd_clip = out_dir / "motion_1080p_8bit.y4m"
    rd_points = {"cpu": [], "gpu": []}
    if rd_clip.exists():
        for crf in (24, 30, 36, 42):
            c_ivf = out_dir / f"rd_cpu_p4_crf{crf}.ivf"
            g_ivf = out_dir / f"rd_gpu_p4_crf{crf}.ivf"
            rc = run_encode(enc, rd_clip, c_ivf, 4, crf, False)
            rg = run_encode(enc, rd_clip, g_ivf, 4, crf, True)
            qc = verify_and_measure_quality(c_ivf, rd_clip)
            qg = verify_and_measure_quality(g_ivf, rd_clip)
            rd_points["cpu"].append({"crf": crf, "kbps": rc["bitrate_kbps"], "psnr": qc["psnr_avg"], "ssim": qc["ssim_all"]})
            rd_points["gpu"].append({"crf": crf, "kbps": rg["bitrate_kbps"], "psnr": qg["psnr_avg"], "ssim": qg["ssim_all"]})
        try:
            bdr = bd_rate(
                [p["kbps"] for p in rd_points["cpu"]],
                [p["psnr"] for p in rd_points["cpu"]],
                [p["kbps"] for p in rd_points["gpu"]],
                [p["psnr"] for p in rd_points["gpu"]],
            )
            print(f"\n4-Point RD Curve BD-Rate (1080p Motion P4, CRF 24/30/36/42): {bdr:+.3f}% (negative = GPU better)")
        except Exception as exc:
            bdr = None
            print(f"\nBD-rate skipped ({exc}); raw RD points saved to JSON.")
    else:
        bdr = None

    Path(args.json).write_text(json.dumps({"cases": results, "rd_curve_p4": rd_points, "bd_rate_psnr_pct": bdr}, indent=2))
    print(f"Saved JSON report to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
