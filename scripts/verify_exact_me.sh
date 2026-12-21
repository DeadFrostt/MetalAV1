#!/usr/bin/env bash
# End-to-end check for the exact GPU offloads: every encode with exact GPU HME (METALAV1_ME_EXACT=1),
# with exact HME plus the opt-in level-1 stage (METALAV1_HME_L1=1, off by default since Phase 11),
# and with exact HME + the opt-in exact GPU CDEF search (METALAV1_CDEF_EXACT=1), must be
# byte-identical to the CPU-only encode (METALAV1_GPU=0) of the same input and options; so must the
# CPU-only encode with the Arm RDOQ context path switched off (METALAV1_RDOQ_NZ_CTX=0).
# Usage: scripts/verify_exact_me.sh [encoder] ; exits 77 (skip) without test clips.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENC="${1:-$ROOT/build/metalav1/bin/metalav1_enc}"
CLIPS=("$ROOT"/build/test_clips/real_*_1080p.y4m)
[[ -e "${CLIPS[0]}" ]] || { echo "SKIP: no build/test_clips/real_*_1080p.y4m"; exit 77; }
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
fail=0; runs=0
for clip in "${CLIPS[@]}"; do
  for preset in 2 4 6 10; do
    METALAV1_GPU=0 "$ENC" -i "$clip" -b "$TMP/cpu.ivf" --preset "$preset" --crf 32 -n 24 >/dev/null 2>&1
    METALAV1_ME_EXACT=1 METALAV1_STATS=1 "$ENC" -i "$clip" -b "$TMP/gpu.ivf" --preset "$preset" --crf 32 -n 24 \
      >/dev/null 2>"$TMP/gpu.log"
    hits=$(grep -ao 'hits=[0-9]*' "$TMP/gpu.log" | head -1 || true)
    l1=$(grep -ao 'L1: planned=[0-9]* jobs=[0-9]* hits=[0-9]*' "$TMP/gpu.log" | sed 's/planned=[0-9]* //' || true)
    runs=$((runs + 1))
    if cmp -s "$TMP/cpu.ivf" "$TMP/gpu.ivf"; then
      echo "ok   $(basename "$clip") P$preset HME ($hits; $l1)"
    else
      echo "FAIL $(basename "$clip") P$preset: exact-GPU HME bitstream differs from CPU-only"; fail=1
    fi
    # Exact HME level 1 is opt-in since Phase 11 (METALAV1_HME_L1=1): the same bit-identical requirement.
    METALAV1_ME_EXACT=1 METALAV1_HME_L1=1 METALAV1_STATS=1 "$ENC" -i "$clip" -b "$TMP/gpu_l1.ivf" --preset "$preset" \
      --crf 32 -n 24 >/dev/null 2>"$TMP/gpu_l1.log"
    l1stats=$(grep -ao 'L1: planned=[0-9]* jobs=[0-9]* hits=[0-9]*' "$TMP/gpu_l1.log" | sed 's/planned=[0-9]* //' || true)
    if cmp -s "$TMP/cpu.ivf" "$TMP/gpu_l1.ivf"; then
      echo "ok   $(basename "$clip") P$preset HME+L1 (${l1stats:-no L1 stats})"
    else
      echo "FAIL $(basename "$clip") P$preset: exact-GPU HME level-1 bitstream differs from CPU-only"; fail=1
    fi
    # The Arm RDOQ path with precomputed contexts (default on) must not change the bitstream either.
    METALAV1_GPU=0 METALAV1_RDOQ_NZ_CTX=0 "$ENC" -i "$clip" -b "$TMP/cpu_rdoq_ref.ivf" --preset "$preset" --crf 32 -n 24 \
      >/dev/null 2>&1
    if cmp -s "$TMP/cpu.ivf" "$TMP/cpu_rdoq_ref.ivf"; then
      echo "ok   $(basename "$clip") P$preset RDOQ context path on == off"
    else
      echo "FAIL $(basename "$clip") P$preset: RDOQ context path changes the bitstream"; fail=1
    fi
    METALAV1_ME_EXACT=1 METALAV1_CDEF_EXACT=1 METALAV1_STATS=1 "$ENC" -i "$clip" -b "$TMP/gpu_cdef.ivf" --preset "$preset" \
      --crf 32 -n 24 >/dev/null 2>"$TMP/gpu_cdef.log"
    cdef=$(grep -a 'exact CDEF' "$TMP/gpu_cdef.log" | grep -ao 'fb hits=[0-9]*' || true)
    if cmp -s "$TMP/cpu.ivf" "$TMP/gpu_cdef.ivf"; then
      echo "ok   $(basename "$clip") P$preset HME+CDEF ($cdef)"
    else
      echo "FAIL $(basename "$clip") P$preset: exact-GPU HME+CDEF bitstream differs from CPU-only"; fail=1
    fi
  done
done
[[ $runs -gt 0 ]] || exit 77
exit $fail
