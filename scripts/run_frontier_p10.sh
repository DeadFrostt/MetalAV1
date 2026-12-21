#!/usr/bin/env bash
# Section 10 frontier: the per-picture entropy-context inheritance gate at P6/P7 against SVT-AV1 P5..P9
# (CPU-only = upstream behaviour). g_* = shipped defaults; h_* = defaults + exact GPU HME enabled at these presets
# (METALAV1_HME_MAX_PRESET=7, level-1 stage off as shipped); k_* = the same with the opt-in HME level-1 stage
# (METALAV1_HME_L1=1); a_* = inheritance off for every picture.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
ENC=${ENC:-build/metalav1/bin/metalav1_enc}
NM="arg=--allow-mmap-file 0"
CFG=()
for p in 5 6 7 8 9; do CFG+=(--config "svt_p$p=svt:P$p:gpu=0:$NM"); done
for p in 6 7; do
  CFG+=(--config "g_p$p=svt:P$p:gpu=1:env=METALAV1_HME_MAX_PRESET=5:$NM")
  CFG+=(--config "h_p$p=svt:P$p:gpu=1:env=METALAV1_HME_MAX_PRESET=7:$NM")
done
CFG+=(--config "k_p6=svt:P6:gpu=1:env=METALAV1_HME_MAX_PRESET=7,METALAV1_HME_L1=1:$NM")
CFG+=(--config "a_p6=svt:P6:gpu=1:env=METALAV1_HME_MAX_PRESET=5,METALAV1_CDF_INHERIT=0:$NM")
mkdir -p build/frontier
for clip in ${CLIPS:-real_park_joy_1080p real_pedestrian_1080p crowd_run_1080p50 rush_hour_1080p25 ducks_take_off_1080p50 in_to_tree_1080p50 old_town_cross_1080p50 riverbed_1080p25 station2_1080p25 sunflower_1080p25 tractor_1080p25 blue_sky_1080p25}; do
  python3 scripts/frontier.py --enc "$ENC" -i build/test_clips/$clip.y4m "${CFG[@]}" --anchor svt_p6 \
    --repeats "${REPEATS:-1}" --json build/frontier/p10_$clip.json --work-dir build/frontier/p10_$clip
  rm -rf build/frontier/p10_$clip   # bitstreams: ~1 GB per clip
done
