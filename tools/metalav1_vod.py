#!/usr/bin/env python3
"""MetalAV1 Phase 4.1 Chunked Multi-Instance VOD Encoder for Apple Silicon.

Uses zero-waste Y4M byte-offset slicing to stream independent GOP chunks into
parallel metalav1_enc workers (saturating all Apple Silicon P+E cores + Metal/ANE),
then losslessly concatenates the AV1 bitstreams and optionally verifies with libdav1d.
"""

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


def parse_y4m_layout(path: Path) -> tuple[bytes, int, int, int]:
    """Return (header_line_bytes, first_frame_offset, frame_record_bytes, total_frames)."""
    with path.open("rb") as f:
        hdr_line = f.readline()
        first_offset = f.tell()
        frame_hdr = f.readline()
        if not frame_hdr.startswith(b"FRAME"):
            raise RuntimeError(f"Unexpected Y4M frame marker: {frame_hdr!r}")
        frame_hdr_len = len(frame_hdr)

    hdr_str = hdr_line.decode("ascii", errors="replace")
    w = int(re.search(r"\bW(\d+)", hdr_str).group(1))
    h = int(re.search(r"\bH(\d+)", hdr_str).group(1))
    is_10bit = ("p10" in hdr_str or "C420p10" in hdr_str)
    bps = 2 if is_10bit else 1
    payload_bytes = (w * h * 3 // 2) * bps
    frame_record_bytes = frame_hdr_len + payload_bytes

    file_size = path.stat().st_size
    total_frames = (file_size - first_offset) // frame_record_bytes
    return hdr_line, first_offset, frame_record_bytes, total_frames


def split_ranges(total_frames: int, nchunks: int, align: int = 0) -> list[tuple[int, int, int]]:
    """Split [0, total_frames) into nchunks (idx, start, count) ranges.

    With align > 0 every internal boundary is rounded to the nearest multiple of `align`
    (empty chunks are dropped), so the extra keyframe each chunk starts with lands on a
    mini-GOP / keyint boundary instead of mid-GOP.
    """
    bounds = [round(i * total_frames / nchunks) for i in range(nchunks + 1)]
    if align > 0:
        bounds = [0] + [min(total_frames, round(b / align) * align) for b in bounds[1:-1]] + [total_frames]
    ranges = []
    for a, b in zip(bounds, bounds[1:]):
        if b > a:
            ranges.append((len(ranges), a, b - a))
    return ranges


def encode_chunk(idx: int, enc_bin: Path, src: Path, out_ivf: Path,
                 hdr_line: bytes, first_offset: int, frame_record_bytes: int,
                 start_frame: int, num_frames: int, preset: int, crf: int,
                 lp: int, use_gpu: bool, use_qos: bool, use_vt_me: bool) -> dict:
    env = os.environ.copy()
    env["METALAV1_GPU"] = "1" if use_gpu else "0"
    env["METALAV1_QOS"] = "1" if use_qos else "0"
    env["METALAV1_VT_ME"] = "1" if use_vt_me else "0"
    env["METALAV1_STATS"] = "0"

    cmd = [
        str(enc_bin),
        "-i", "stdin",
        "-n", str(num_frames),
        "-b", str(out_ivf),
        "--preset", str(preset),
        "--crf", str(crf),
        "--lp", str(lp),
        "--progress", "0",
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        proc.stdin.write(hdr_line)
        with src.open("rb") as f:
            f.seek(first_offset + start_frame * frame_record_bytes)
            remaining = num_frames * frame_record_bytes
            buf_sz = 4 * 1024 * 1024
            while remaining > 0:
                chunk = f.read(min(buf_sz, remaining))
                if not chunk:
                    break
                proc.stdin.write(chunk)
                remaining -= len(chunk)
        proc.stdin.close()
    except BrokenPipeError:
        pass
    proc.stdin = None  # already closed; Python 3.9's communicate() would flush it again
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"Chunk {idx} failed (rc={proc.returncode}): {err.decode('utf-8', 'replace')}")
    dt = time.perf_counter() - t0
    return {"idx": idx, "frames": num_frames, "wall_s": dt, "bytes": out_ivf.stat().st_size}


def main() -> int:
    ap = argparse.ArgumentParser(description="MetalAV1 Zero-Skip Chunked VOD Encoder")
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--enc", default="build/metalav1/bin/metalav1_enc")
    ap.add_argument("--preset", type=int, default=4)
    ap.add_argument("--crf", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunks", type=int, default=0)
    ap.add_argument("--lp", type=int, default=2)
    ap.add_argument("--gpu", type=int, default=1, choices=[0, 1])
    ap.add_argument("--qos", type=int, default=1, choices=[0, 1])
    ap.add_argument("--vt-me", type=int, default=0, choices=[0, 1])
    ap.add_argument("--align", type=int, default=0,
                    help="snap chunk boundaries to multiples of N frames (e.g. the mini-GOP or keyint "
                         "length) so each chunk's forced keyframe replaces a GOP boundary; 0 = even split")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    src = Path(args.input).resolve()
    out = Path(args.output).resolve()
    enc = Path(args.enc).resolve()

    hdr_line, first_offset, frame_rec, total_frames = parse_y4m_layout(src)
    nchunks = args.chunks if args.chunks > 0 else args.workers
    nchunks = max(1, min(nchunks, total_frames // 32 or 1))

    ranges = split_ranges(total_frames, nchunks, args.align)
    nchunks = len(ranges)

    tmp_dir = Path(tempfile.mkdtemp(prefix="metalav1_vod_"))
    try:
        t0 = time.perf_counter()
        chunk_paths = [tmp_dir / f"chunk_{i:04d}.ivf" for i in range(nchunks)]

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(encode_chunk, i, enc, src, chunk_paths[i],
                          hdr_line, first_offset, frame_rec, sf, nf,
                          args.preset, args.crf, args.lp,
                          bool(args.gpu), bool(args.qos), bool(args.vt_me))
                for (i, sf, nf) in ranges
            ]
            for f in futs:
                f.result()

        concat_list = tmp_dir / "chunks.txt"
        concat_list.write_text("".join(f"file '{p}'\n" for p in chunk_paths))
        fmt = "ivf" if out.suffix.lower() == ".ivf" else "matroska"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-f", "concat", "-safe", "0", "-i", str(concat_list),
             "-c", "copy", "-f", fmt, str(out)],
            check=True,
        )
        wall_s = time.perf_counter() - t0
        eff_fps = total_frames / wall_s
        size_b = out.stat().st_size
        kbps = (size_b * 8.0 / 1000.0) / (total_frames / 25.0)

        print(f"MetalAV1 VOD ({args.workers}w x lp={args.lp}, chunks={nchunks}, gpu={args.gpu}, qos={args.qos}): "
              f"{total_frames}f in {wall_s:.3f}s -> {eff_fps:.2f} fps | {size_b} B (~{kbps:.1f} kbps@25fps)")

        if args.verify:
            dec = subprocess.run(
                ["ffmpeg", "-v", "error", "-c:v", "libdav1d", "-i", str(out), "-f", "null", "-"],
                capture_output=True, text=True
            )
            if dec.returncode != 0 or dec.stderr.strip():
                print(f"ERROR: dav1d verify failed: {dec.stderr}")
                return 1
            print("dav1d verify: PASS (0 errors)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
