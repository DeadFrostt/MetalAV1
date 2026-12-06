#!/usr/bin/env bash
# Phase 7.1 baseline: SVT P2..P8 reference curve vs MetalAV1 (GPU) P3..P7, same binary, buffered input.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
ENC=${ENC:-build/metalav1/bin/metalav1_enc}
NM="arg=--allow-mmap-file 0"
CFG=()
for p in 2 3 4 5 6 7 8; do CFG+=(--config "svt_p$p=svt:P$p:$NM"); done
for p in 3 4 5 6 7; do CFG+=(--config "metal_p$p=svt:P$p:gpu=1:$NM"); done
for clip in real_park_joy_1080p real_pedestrian_1080p; do
  python3 scripts/frontier.py --enc "$ENC" -i build/test_clips/$clip.y4m "${CFG[@]}" --anchor svt_p4 \
    --repeats 1 --json build/frontier/p7_$clip.json --work-dir build/frontier/p7_$clip
done
