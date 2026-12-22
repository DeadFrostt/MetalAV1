#!/usr/bin/env bash
# Host-emulator check of the approximate-GPU-ME TPL-EOB gate (no Metal needed).
#
# At P8-P9 the approximate Metal ME lane is only submitted for pictures whose mini-GOP keeps entropy-context
# inheritance OFF (high TPL EOB density). Low-EOB mini-GOPs (static/grainy, low-bitrate content such as
# snow_mnt at CRF 30-42) keep inheritance on, are CPU-bound on entropy coding, and run SVT's own CPU ME: they
# must not reach the approximate-ME bridge at all, so no Metal device is created for them and their output is
# identical to CPU-only SVT-AV1. The emulator's approximate-ME bridge records the requests that reach it
# ("[MetalAV1 emu] approximate ME requests=N" with METALAV1_STATS=1) without running them.
#
# Usage: tools/host_emu/verify_me_gate.sh [build dir]
# Needs ffmpeg to synthesize the clips. Exit codes: 0 pass, 1 fail, 77 skip (no ffmpeg / no build).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="${1:-$ROOT/build/host_emu}"
ENC="$BUILD/bin/SvtAv1EncApp"
[[ -x "$ENC" ]] || { echo "SKIP: $ENC not built"; exit 77; }
command -v ffmpeg >/dev/null || { echo "SKIP: ffmpeg not found"; exit 77; }

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
# low.y4m : one static frame looped, with light temporal grain -> TPL EOB density far below the P8/P9 gate (750)
# high.y4m: mandelbrot zoom, new detail every frame -> TPL EOB density above the gate in every mini-GOP
# mixed.y4m: low mini-GOP followed by high mini-GOP -> gate must switch per mini-GOP
ffmpeg -hide_banner -loglevel error -y -f lavfi -i "testsrc2=size=640x360:rate=30,format=yuv420p" \
  -vf "trim=end_frame=1,loop=loop=-1:size=1:start=0,noise=alls=6:allf=t+u" -frames:v 32 -pix_fmt yuv420p "$TMP/low.y4m"
ffmpeg -hide_banner -loglevel error -y -f lavfi -i "mandelbrot=size=640x360:rate=30,format=yuv420p" \
  -frames:v 32 -pix_fmt yuv420p "$TMP/high.y4m"
cat "$TMP/low.y4m" "$TMP/high.y4m" > "$TMP/mixed.y4m"

fail=0
# run <log> <frames> <clip> <preset> <rate-control args> [ENV=VAL ...] -> encodes, sets REQS and LAST
run() {
  local log="$1" frames="$2" clip="$3" preset="$4" rc="$5"; shift 5
  env METALAV1_STATS=1 METALAV1_CDF_LAG=0 "$@" "$ENC" -i "$clip" --preset "$preset" $rc -n "$frames" -b "$TMP/out.ivf" \
    >/dev/null 2>"$log"
  local line
  line=$(grep -a 'approximate ME requests=' "$log" | tail -1 || true)
  REQS=$(sed -n 's/.*approximate ME requests=\([0-9]*\).*/\1/p' <<<"$line")
  LAST=$(sed -n 's/.*last picture=\([0-9]*\).*/\1/p' <<<"$line")
  [[ -n "$REQS" ]] || { echo "FAIL: no emulator stats line in $log"; REQS=-1; LAST=-1; }
}
# expect <name> <actual> <op> <expected>
expect() {
  local name="$1" actual="$2" op="$3" expected="$4" ok=0
  case "$op" in
    eq) [[ "$actual" == "$expected" ]] && ok=1 ;;
    gt) [[ "$actual" -gt "$expected" ]] && ok=1 ;;
    lt) [[ "$actual" -lt "$expected" ]] && ok=1 ;;
  esac
  if [[ $ok == 1 ]]; then echo "ok   $name ($actual)"; else echo "FAIL $name: got $actual, expected $op $expected"; fail=1; fi
}

# 1. Low-EOB clip at P8: inheritance stays on, the gate skips every approximate ME request (0 Metal work).
run "$TMP/low_p8.log" 32 "$TMP/low.y4m" 8 "--crf 30"
expect "low-EOB clip, P8, gate on: no approximate ME requests" "$REQS" eq 0
cp "$TMP/out.ivf" "$TMP/low_p8.ivf"
# ... and the encode is byte-identical to CPU-only SVT (same path as stock: SVT's CPU ME, inheriting CDFs).
run "$TMP/low_p8_b.log" 32 "$TMP/low.y4m" 8 "--crf 30"
cmp -s "$TMP/low_p8.ivf" "$TMP/out.ivf" && echo "ok   low-EOB clip, P8: deterministic bitstream" || { echo "FAIL: repeated run differs"; fail=1; }
env METALAV1_GPU=0 "$ENC" -i "$TMP/low.y4m" --preset 8 --crf 30 -n 32 -b "$TMP/low_cpu.ivf" >/dev/null 2>&1
cmp -s "$TMP/low_p8.ivf" "$TMP/low_cpu.ivf" && echo "ok   low-EOB clip, P8: bitstream == CPU-only (METALAV1_GPU=0)" || { echo "FAIL: gated encode differs from CPU-only"; fail=1; }

# ... which holds for the ME gate itself: METALAV1_CDF_LAG=0 above. By default these pictures inherit from an older
# reference, which changes the bitstream but must not bring the approximate ME back.
run "$TMP/low_lag.log" 32 "$TMP/low.y4m" 8 "--crf 30" METALAV1_CDF_LAG=1
expect "low-EOB clip, P8, inheriting from an older reference: requests" "$REQS" eq 0

# 2. Same clip with the gate disabled: every inter picture reaches the lane (proves the clip is low-EOB, not ME-less).
run "$TMP/low_nogate.log" 32 "$TMP/low.y4m" 8 "--crf 30" METALAV1_ME_EOB_GATE=0
expect "low-EOB clip, P8, METALAV1_ME_EOB_GATE=0: requests" "$REQS" eq 31
# 3. P9 is gated too; P10+ is never gated (inheritance is off there and the lane measured a win even on snow_mnt).
run "$TMP/low_p9.log" 32 "$TMP/low.y4m" 9 "--crf 30"
expect "low-EOB clip, P9, gate on: requests" "$REQS" eq 0
run "$TMP/low_p10.log" 32 "$TMP/low.y4m" 10 "--crf 30"
expect "low-EOB clip, P10, gate off by default: requests" "$REQS" eq 31
# 4. Explicit METALAV1_ME_EXACT=0 (approximate ME requested at every preset) bypasses the gate.
run "$TMP/low_exact0.log" 32 "$TMP/low.y4m" 8 "--crf 30" METALAV1_ME_EXACT=0
expect "low-EOB clip, P8, METALAV1_ME_EXACT=0: requests" "$REQS" eq 31

# 5. High-EOB clip at P8: inheritance is off, the gate lets every inter picture through.
run "$TMP/high_p8.log" 32 "$TMP/high.y4m" 8 "--crf 30"
expect "high-EOB clip, P8: requests" "$REQS" eq 31
# 6. Forcing inheritance on turns the lane off for that clip; forcing it off turns the lane on for the low clip.
run "$TMP/high_inh1.log" 32 "$TMP/high.y4m" 8 "--crf 30" METALAV1_CDF_INHERIT=1
expect "high-EOB clip, P8, METALAV1_CDF_INHERIT=1: requests" "$REQS" eq 0
run "$TMP/low_inh0.log" 32 "$TMP/low.y4m" 8 "--crf 30" METALAV1_CDF_INHERIT=0
expect "low-EOB clip, P8, METALAV1_CDF_INHERIT=0: requests" "$REQS" eq 31

# 7. Mixed clip (low mini-GOP then high mini-GOP): only the high mini-GOP's inter pictures are submitted.
run "$TMP/mixed_p8.log" 64 "$TMP/mixed.y4m" 8 "--crf 30"
expect "mixed clip, P8: requests (high mini-GOP only)" "$REQS" eq 31
expect "mixed clip, P8: last submitted picture (in second mini-GOP)" "$LAST" gt 31

# 8. VBR rate control: the gate uses the same TPL EOB density (it does not depend on CRF mode).
run "$TMP/low_vbr.log" 32 "$TMP/low.y4m" 8 "--rc 1 --tbr 2000"
expect "low-EOB clip, P8, VBR: requests" "$REQS" eq 0
run "$TMP/high_vbr.log" 32 "$TMP/high.y4m" 8 "--rc 1 --tbr 2000"
expect "high-EOB clip, P8, VBR: requests" "$REQS" eq 31

# 9. 10-bit low-EOB clip: TPL EOB density is computed for 10-bit too, so the gate applies there as well.
ffmpeg -hide_banner -loglevel error -y -f lavfi -i "testsrc2=size=640x360:rate=30,format=yuv420p10le" \
  -vf "trim=end_frame=1,loop=loop=-1:size=1:start=0,noise=alls=6:allf=t+u" -frames:v 16 -pix_fmt yuv420p10le -strict -1 \
  "$TMP/low10.y4m"
run "$TMP/low10_p8.log" 16 "$TMP/low10.y4m" 8 "--crf 30"
expect "10-bit low-EOB clip, P8, gate on: requests" "$REQS" eq 0
run "$TMP/low10_nogate.log" 16 "$TMP/low10.y4m" 8 "--crf 30" METALAV1_ME_EOB_GATE=0
expect "10-bit low-EOB clip, P8, METALAV1_ME_EOB_GATE=0: requests" "$REQS" eq 15

exit $fail
