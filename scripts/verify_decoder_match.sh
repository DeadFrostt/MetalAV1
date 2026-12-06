#!/usr/bin/env bash
# Decoder-match verification for the GPU encode-pass kernels (ROADMAP 6.5).
#   1. Capture real SVT-AV1 intra predictions (incl. edge prep) and inverse-transform reconstructions
#      while encoding real video (METALAV1_CAPTURE_DIR, sampled 1-in-N across the clip).
#   2. Replay every captured operation on the Metal kernels; require bit-exact equality.
#   3. Require SVT's reconstructed frames (-o) to equal dav1d's decode of the same bitstream.
# (1)+(2) prove GPU == SVT on real data; (3) proves SVT == a conformant decoder.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
BIN=${BIN:-build/metalav1/bin}
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
fail=0
ran=0
command -v dav1d >/dev/null || { echo "SKIP: dav1d not found (brew install dav1d)"; exit 77; }
for spec in "ped:real_pedestrian_1080p:4" "pj:real_park_joy_1080p:4" "pj8:real_park_joy_1080p:8"; do
  IFS=: read -r name clip preset <<< "$spec"
  [ -f "build/test_clips/$clip.y4m" ] || { echo "skip $clip (missing)"; continue; }
  ran=1
  mkdir -p "$WORK/$name"
  METALAV1_GPU=0 METALAV1_CAPTURE_DIR="$WORK/$name" METALAV1_CAPTURE_MAX=40000 METALAV1_CAPTURE_EVERY=23 \
    "$BIN/metalav1_enc" -i "build/test_clips/$clip.y4m" -n 33 --preset "$preset" --crf 30 --progress 0 \
    -b "$WORK/$name.ivf" -o "$WORK/$name.recon.yuv" >/dev/null 2>&1
  dav1d -q -i "$WORK/$name.ivf" -o "$WORK/$name.dav1d.yuv" >/dev/null 2>&1
  if cmp -s "$WORK/$name.recon.yuv" "$WORK/$name.dav1d.yuv"; then
    echo "[PASS] $name P$preset: SVT recon == dav1d decode"
  else
    echo "[FAIL] $name P$preset: SVT recon != dav1d decode"; fail=1
  fi
done
if [ "$ran" -eq 0 ]; then
  echo "SKIP: no test clips in build/test_clips (real_pedestrian_1080p.y4m / real_park_joy_1080p.y4m)"
  exit 77
fi
if "$BIN/metalav1_replay_capture" "$WORK"/ped "$WORK"/pj "$WORK"/pj8; then
  echo "[PASS] all captured operations bit-exact on Metal"
else
  echo "[FAIL] Metal replay mismatches"; fail=1
fi
exit $fail
