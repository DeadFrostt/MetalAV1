#!/usr/bin/env bash
# Phase 12 A/B on a Mac: picture scheduling and inheriting CDFs from an older reference (docs/BENCHMARKS.md section 12).
#   scripts/bench_phase12.sh build/test_clips/snow_mnt_1080p.y4m build/test_clips/real_park_joy_1080p.y4m ...
# old = defaults before Phase 12; wait = + wait for the primary reference only; prio = + priority; thr = + MD threads;
# new = shipped defaults (P6-P9 gated pictures also inherit from an older reference). At P4 every variant must be "=".
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -gt 0 ]] || { sed -n '2,6p' "$0"; exit 1; }
W=METALAV1_CDF_WAIT_ALL P=METALAV1_MD_PRIO T=METALAV1_MD_THREADS L=METALAV1_CDF_LAG
python3 scripts/ab_matrix.py --presets ${PRESETS:-4 6 8 10} --crfs ${CRFS:-30} --rounds "${ROUNDS:-5}" \
  --variant "old=$W=1,$P=0,$T=0,$L=0" --variant "wait=$P=0,$T=0,$L=0" --variant "prio=$T=0,$L=0" \
  --variant "thr=$L=0" --variant "new=" "$@"
