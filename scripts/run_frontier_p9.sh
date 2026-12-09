#!/usr/bin/env bash
# Section 9 frontier: SVT-AV1 P5..P13 (CPU-only, entropy-context inheritance on = upstream behaviour) against
# MetalAV1 with inheritance off (a_*), plus the Metal ME lane (b_*) or the exact GPU HME (c_*).
# Long clips (build/test_clips/loop3_*.y4m) so that process start-up does not dominate at 300-500 fps.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
ENC=${ENC:-build/metalav1/bin/metalav1_enc}
NM="arg=--allow-mmap-file 0"
CFG=()
for p in 5 6 7 8 9 10 11 12 13; do CFG+=(--config "svt_p$p=svt:P$p:gpu=0:env=METALAV1_CDF_INHERIT=1:$NM"); done
for p in 5 6 7 8 10 12; do CFG+=(--config "a_p$p=svt:P$p:gpu=0:env=METALAV1_CDF_INHERIT=0:$NM"); done
for p in 6 8 10 12; do
  CFG+=(--config "b_p$p=svt:P$p:gpu=1:env=METALAV1_CDF_INHERIT=0,METALAV1_ME_EXACT=0,METALAV1_BRAIN=0:$NM")
done
for p in 5 6 7; do
  CFG+=(--config "c_p$p=svt:P$p:gpu=1:env=METALAV1_CDF_INHERIT=0,METALAV1_ME_EXACT=1,METALAV1_HME_L1=0:$NM")
done
mkdir -p build/frontier
for clip in ${CLIPS:-loop3_park_joy_1080p loop3_pedestrian_1080p}; do
  python3 scripts/frontier.py --enc "$ENC" -i build/test_clips/$clip.y4m "${CFG[@]}" --anchor svt_p8 \
    --repeats "${REPEATS:-1}" --json build/frontier/p9_$clip.json --work-dir build/frontier/p9_$clip
done
