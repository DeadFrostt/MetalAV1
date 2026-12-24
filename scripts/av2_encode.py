#!/usr/bin/env python3
"""Encode a video to AV2 with several SVT-AV2 encoders side by side, one scene each.

  python3 scripts/av2_encode.py INPUT OUTPUT.ivf --encoder svtav2 [--crf 170] [--preset 5] [-- EXTRA ENCODER OPTIONS]

One SVT-AV2 process keeps only about four cores busy and does not start new scenes with a key frame. Here the video is cut
at scene changes (and at least every --max-scene frames), each part is encoded on its own by a single-threaded
encoder, and the parts are joined. Every part starts with a key frame, so seeking works as usual. The result does
not depend on the number of workers. INPUT is a .y4m file, or anything ffmpeg can read.
"""
import argparse, concurrent.futures as cf, os, struct, subprocess, sys, tempfile, threading, time
import numpy as np


def read_header(f):
    line = f.readline()
    if not line.startswith(b"YUV4MPEG2"):
        sys.exit("not a y4m stream")
    tag = {t[:1]: t[1:].decode() for t in line.split()[1:]}
    w, h, c = int(tag[b"W"]), int(tag[b"H"]), tag.get(b"C", "420")
    if not c.startswith("420"):
        sys.exit(f"only 4:2:0 video is supported, not {c}")
    deep = 2 if "p10" in c else 1
    if deep == 1 and "p1" in c:
        sys.exit(f"only 8-bit and 10-bit video is supported, not {c}")
    return line, w, h, deep, (w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2)) * deep


class Cuts:
    """Scene changes from small luma images: a jump that stands out from the frames before it."""

    def __init__(self, w, h, deep):
        self.w, self.h, self.deep, self.last, self.hist, self.recent = w, h, deep, None, None, []

    def is_cut(self, frame):
        y = np.frombuffer(frame, np.uint16 if self.deep == 2 else np.uint8, self.w * self.h).reshape(self.h, self.w)
        s = max(1, self.h // 135)
        small = y[s // 2::s, s // 2::s].astype(np.float32) / (4 if self.deep == 2 else 1)
        hist = np.histogram(small, 32, (0, 256))[0] / small.size
        if self.last is None:
            self.last, self.hist = small, hist
            return True
        diff, move = float(np.abs(small - self.last).mean()), float(np.abs(hist - self.hist).sum())
        usual = max(self.recent, default=0)
        cut = diff > 10 and diff > 2.5 * usual + 4 and move > 0.25 or diff > 35 and diff > 1.5 * usual and move > 0.15
        self.recent = [] if cut else (self.recent + [diff])[-8:]
        self.last, self.hist = small, hist
        return cut


def memory_gb():
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input"), ap.add_argument("output")
    ap.add_argument("--encoder", default="svtav2")
    ap.add_argument("--crf", default="170")
    ap.add_argument("--preset", default="5")
    ap.add_argument("--workers", type=int, default=0, help="encoders at the same time (default: cores, limited by memory)")
    ap.add_argument("--lp", default="1", help="threads level of each encoder")
    ap.add_argument("--max-scene", type=int, default=161)
    ap.add_argument("--min-scene", type=int, default=24)
    ap.add_argument("--no-scene-cuts", action="store_true", help="only cut every --max-scene frames")
    ap.add_argument("--tmp", help="folder for parts waiting to be encoded")
    args = ap.parse_args(argv)
    if args.input.endswith(".y4m"):
        dec, src = None, open(args.input, "rb")
    else:
        dec = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-i", args.input, "-map", "0:v:0", "-f", "yuv4mpegpipe",
                                "-strict", "-1", "-"], stdout=subprocess.PIPE)
        src = dec.stdout
    head, w, h, deep, size = read_header(src)
    need = 0.25 + 0.55 * w * h * deep / (1920 * 1080)
    workers = args.workers or max(1, min(os.cpu_count(), int(memory_gb() * 0.6 / need)))
    room, cuts, t0 = threading.Semaphore(workers + 1), Cuts(w, h, deep), time.time()

    def encode(path, start, n):
        ivf = path + ".ivf"
        try:
            r = subprocess.run([args.encoder, "-i", path, "-b", ivf, "--preset", args.preset, "--crf", args.crf, "--lp", args.lp,
                                "--keyint", "-1", *extra], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if r.returncode:
                raise RuntimeError(f"encoder failed on frames {start}-{start + n - 1}:\n" + r.stdout.decode(errors="replace")[-1500:])
            print(f"frames {start}-{start + n - 1}: {os.path.getsize(ivf)} bytes, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
            return ivf, start
        finally:
            os.remove(path)
            room.release()

    with tempfile.TemporaryDirectory(dir=args.tmp) as tmp, cf.ThreadPoolExecutor(workers) as pool:
        jobs, part, start, count = [], None, 0, 0

        def close():
            part.close()
            jobs.append(pool.submit(encode, part.name, start, count - start))

        while True:
            mark = src.readline()
            frame = src.read(size) if mark.startswith(b"FRAME") else b""
            if len(frame) < size:
                break
            cut = cuts.is_cut(frame) and not args.no_scene_cuts
            if part is None or count - start >= args.max_scene or cut and count - start >= args.min_scene:
                if part:
                    close()
                room.acquire()
                if bad := next((j for j in jobs if j.done() and j.exception()), None):
                    raise bad.exception()
                part, start = open(f"{tmp}/{count}.y4m", "wb"), count
                part.write(head)
            part.write(b"FRAME\n" + frame)
            count += 1
        if part is None:
            sys.exit("no frames")
        close()
        if dec and dec.wait():
            sys.exit("ffmpeg could not read the whole input")
        units = 0
        with open(args.output + ".part", "wb") as out:
            for job in jobs:
                ivf, start = job.result()
                with open(ivf, "rb") as f:
                    header = f.read(32)
                    if not units:
                        out.write(header)
                    while unit := f.read(12):
                        n, pts = struct.unpack("<IQ", unit)
                        out.write(struct.pack("<IQ", n, pts + start) + f.read(n))
                        units += 1
                os.remove(ivf)
            out.seek(24)
            out.write(struct.pack("<I", units))
        os.replace(args.output + ".part", args.output)
    dt = time.time() - t0
    print(f"{count} frames in {len(jobs)} parts, {os.path.getsize(args.output)} bytes, {dt:.1f} s, {count / dt:.2f} fps, {workers} workers",
          file=sys.stderr)


if __name__ == "__main__":
    main()
