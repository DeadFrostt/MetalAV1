#!/usr/bin/env bash
# Frontier sweep v2 (2026-12-05): every single-process arm uses buffered input
# (--allow-mmap-file 0), removing the macOS mmap main-thread bottleneck from BOTH CPU and GPU arms.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
NM="arg=--allow-mmap-file 0"
CFG=(
  --config "svt_p4=svt:P4:$NM" --config "svt_p6=svt:P6:$NM" --config "svt_p8=svt:P8:$NM"
  --config "svt_p10=svt:P10:$NM" --config "svt_p12=svt:P12:$NM"
  --config "metal_p4=svt:P4:gpu=1:$NM" --config "metal_p6=svt:P6:gpu=1:$NM"
  --config "metal_p8=svt:P8:gpu=1:$NM"
  --config "metal_p10_nobrain=svt:P10:gpu=1:env=METALAV1_BRAIN=0:$NM"
  --config "metal_p12_nobrain=svt:P12:gpu=1:env=METALAV1_BRAIN=0:$NM"
  --config vod_p10_w2lp5=vod:P10:w2:lp5:align=64
  --config vod_p12_w2lp5=vod:P12:w2:lp5:align=64
)
mkdir -p build/frontier
python3 scripts/frontier.py -i build/test_clips/loop3_pedestrian_1080p.y4m "${CFG[@]}" --anchor svt_p4 \
  --repeats 1 --json build/frontier/v2_pedestrian_x3.json --work-dir build/frontier/v2_pedestrian_x3
python3 scripts/frontier.py -i build/test_clips/real_park_joy_1080p.y4m "${CFG[@]}" --anchor svt_p4 \
  --repeats 2 --json build/frontier/v2_park_joy.json --work-dir build/frontier/v2_park_joy
