#!/usr/bin/env bash
# Full speed-vs-BD-rate frontier sweep (Step 1/2 of the 2026-12 plan).
# Usage: scripts/run_frontier_sweep.sh [repeats_primary] [repeats_secondary]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
R1="${1:-3}"; R2="${2:-1}"
CFG=(
  --config svt_p2=svt:P2 --config svt_p4=svt:P4 --config svt_p6=svt:P6
  --config svt_p8=svt:P8 --config svt_p10=svt:P10 --config svt_p12=svt:P12
  --config metal_p4=svt:P4:gpu=1 --config metal_p8=svt:P8:gpu=1
  --config vod_p4_w3lp4=vod:P4:w3:lp4:align=64
  --config vod_p8_w4lp3=vod:P8:w4:lp3:align=64
  --config vod_p10_w4lp3=vod:P10:w4:lp3:align=64
  --config vod_p12_w2lp5=vod:P12:w2:lp5:align=64
  --config vod_p12_w4lp3=vod:P12:w4:lp3:align=64
  --config vod_p12_w5lp2=vod:P12:w5:lp2:align=32
)
mkdir -p build/frontier
python3 scripts/frontier.py -i build/test_clips/real_park_joy_1080p.y4m "${CFG[@]}" --anchor svt_p4 \
  --repeats "$R1" --json build/frontier/park_joy.json --work-dir build/frontier/park_joy
python3 scripts/frontier.py -i build/test_clips/real_pedestrian_1080p.y4m "${CFG[@]}" --anchor svt_p4 \
  --repeats "$R2" --json build/frontier/pedestrian.json --work-dir build/frontier/pedestrian
