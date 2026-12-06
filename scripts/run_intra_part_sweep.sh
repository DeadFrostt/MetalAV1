#!/usr/bin/env bash
# Stage 3a quality/speed: all-intra (--keyint 1) SVT PD0 partitioning vs GPU open-loop intra partition.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
PRESET=${1:-8}
A="arg=--keyint 1 --allow-mmap-file 0"
CFG=(--config "svt=svt:P$PRESET:gpu=1:$A")
for lam in ${LAMBDAS:-0.5 1 2 4}; do
  CFG+=(--config "gpu_l$lam=svt:P$PRESET:gpu=1:env=METALAV1_GPU_INTRA_PART=1,METALAV1_GPU_PART_LAMBDA=$lam:$A")
done
for clip in ped60_1080p pj60_1080p; do
  python3 scripts/frontier.py --enc "${ENC:-build/metalav1/bin/metalav1_enc}" -i build/test_clips/$clip.y4m "${CFG[@]}" --anchor svt --repeats 1 \
    --json build/frontier/intra_part_P${PRESET}_$clip.json --work-dir build/frontier/intra_part_P${PRESET}_$clip
done
