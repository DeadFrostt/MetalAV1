#!/usr/bin/env bash
# Stage 2 verification sweep: CPU SVT vs MetalAV1 (mini-GOP GPU pre-submit, preset brain default),
# buffered input on every arm.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
NM="arg=--allow-mmap-file 0"
CFG=()
for p in 4 8 10 12; do
  CFG+=(--config "svt_p$p=svt:P$p:$NM" --config "metal_p$p=svt:P$p:gpu=1:$NM")
done
python3 scripts/frontier.py -i build/test_clips/loop3_pedestrian_1080p.y4m "${CFG[@]}" --anchor svt_p4 \
  --repeats 1 --json build/frontier/s2_pedestrian_x3.json --work-dir build/frontier/s2_pedestrian_x3
python3 scripts/frontier.py -i build/test_clips/real_park_joy_1080p.y4m "${CFG[@]}" --anchor svt_p4 \
  --repeats 2 --json build/frontier/s2_park_joy.json --work-dir build/frontier/s2_park_joy
