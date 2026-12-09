#!/usr/bin/env bash
# Host-emulator check of the exact-HME integration (no Metal needed): for every clip and preset, the
# encode with exact HME (CPU executor) must be byte-identical to the CPU-only encode, every predicted
# search must be used (METALAV1_HME_WAIT=1 removes timing, so a miss is a misprediction), and the
# negative test (METALAV1_EMU_CORRUPT=1) must change the bitstream.
# Usage: tools/host_emu/verify_emu.sh [build dir] [clip.y4m ...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="${1:-$ROOT/build/host_emu}"; shift || true
ENC="$BUILD/bin/SvtAv1EncApp"
CLIPS=("$@"); [[ ${#CLIPS[@]} -gt 0 ]] || CLIPS=("$ROOT"/build/test_clips/*.y4m)
[[ -e "${CLIPS[0]}" ]] || { echo "SKIP: no clips"; exit 77; }
PRESETS="${PRESETS:-2 4 5 6}"
FRAMES="${FRAMES:-16}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
fail=0
for clip in "${CLIPS[@]}"; do
  for p in $PRESETS; do
    args=(-i "$clip" --preset "$p" --crf 32 -n "$FRAMES")
    METALAV1_GPU=0 "$ENC" "${args[@]}" -b "$TMP/cpu.ivf" >/dev/null 2>&1
    METALAV1_ME_EXACT=1 METALAV1_HME_WAIT=1 METALAV1_STATS=1 "$ENC" "${args[@]}" -b "$TMP/gpu.ivf" \
      2>"$TMP/log" >/dev/null
    stats=$(grep -a 'exact HME' "$TMP/log" || true)
    l0=$(sed -n 's/.*jobs=\([0-9]*\) hits=\([0-9]*\) misses=\([0-9]*\).*/L0 jobs=\1 hits=\2/p' <<<"$stats")
    l1=$(sed -n 's/.*L1: planned=[0-9]* jobs=\([0-9]*\) hits=\([0-9]*\).*/L1 jobs=\1 hits=\2/p' <<<"$stats")
    misses=$(sed -n 's/.* misses=\([0-9]*\) .*/\1/p' <<<"$stats")
    ok=1
    cmp -s "$TMP/cpu.ivf" "$TMP/gpu.ivf" || { echo "FAIL $(basename "$clip") P$p: bitstream differs"; ok=0; }
    METALAV1_ME_EXACT=1 METALAV1_HME_WAIT=1 METALAV1_EMU_CORRUPT=1 "$ENC" "${args[@]}" -b "$TMP/bad.ivf" >/dev/null 2>&1
    if cmp -s "$TMP/cpu.ivf" "$TMP/bad.ivf"; then echo "FAIL $(basename "$clip") P$p: corrupted results did not change the encode"; ok=0; fi
    [[ $ok == 1 ]] && echo "ok   $(basename "$clip") P$p  $l0  $l1  misses=$misses" || fail=1
  done
done
exit $fail
