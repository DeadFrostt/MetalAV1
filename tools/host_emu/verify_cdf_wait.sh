#!/usr/bin/env bash
# Host-emulator check of the picture scheduling changes (docs/BENCHMARKS.md section 12):
#  1. waiting only for the primary reference's entropy coding, serving mode decision by picture priority and using more
#     mode decision threads are bit-exact: same output as upstream's rules, in every mode upstream itself is
#     deterministic in, and on repeated runs;
#  2. inheriting from an older reference (METALAV1_CDF_LAG=1) is deterministic, and the encoder's reconstruction equals
#     what an independent decoder produces from the bitstream (needs ffmpeg with libdav1d).
#
# Usage: tools/host_emu/verify_cdf_wait.sh <build dir> clip.y4m [clip.y4m ...]     PRESETS="4 6 8 10" RUNS=3
# Exit codes: 0 pass, 1 fail.
set -uo pipefail
ENC="$1/bin/SvtAv1EncApp"; shift
PRESETS="${PRESETS:-4 6 8 10}"; RUNS="${RUNS:-3}"; LIMIT="${LIMIT:-300}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
fail=0
# enc <out> <clip> <args> [ENV=VAL ...]: a hang counts as a failure
enc() {
  local out="$1" clip="$2" args="$3"; shift 3
  # shellcheck disable=SC2086
  env METALAV1_GPU=0 "$@" timeout "$LIMIT" "$ENC" -i "$clip" $args -b "$out" >/dev/null 2>&1 ||
    { echo "FAIL encode error or hang: $(basename "$clip") $args $*"; fail=1; }
}
UP=(METALAV1_CDF_WAIT_ALL=1 METALAV1_MD_PRIO=0 METALAV1_MD_THREADS=0)
exact() { # <clip> <args>
  enc "$TMP/up.ivf" "$1" "$2" "${UP[@]}"
  local ok=1 r
  for r in $(seq "$RUNS"); do
    enc "$TMP/new.ivf" "$1" "$2"
    cmp -s "$TMP/up.ivf" "$TMP/new.ivf" || ok=0
  done
  if [[ $ok == 1 ]]; then echo "ok   exact  $(basename "$1") $2"; else echo "FAIL exact  $(basename "$1") $2"; fail=1; fi
}
lagged() { # <clip> <args>
  local ok=1 r
  enc "$TMP/a.ivf" "$1" "$2 -o $TMP/rec.yuv" METALAV1_CDF_LAG=1
  for r in $(seq "$RUNS"); do
    enc "$TMP/b.ivf" "$1" "$2" METALAV1_CDF_LAG=1
    cmp -s "$TMP/a.ivf" "$TMP/b.ivf" || ok=0
  done
  if [[ $ok == 1 ]]; then echo "ok   lag=1 deterministic  $(basename "$1") $2"; else echo "FAIL lag=1 deterministic  $(basename "$1") $2"; fail=1; fi
  ffmpeg -v error -y -c:v libdav1d -i "$TMP/a.ivf" -f rawvideo "$TMP/dec.yuv" </dev/null
  if [[ -s "$TMP/dec.yuv" ]] && cmp -s "$TMP/rec.yuv" "$TMP/dec.yuv"; then echo "ok   lag=1 recon == dav1d  $(basename "$1") $2"
  else echo "FAIL lag=1 recon == dav1d  $(basename "$1") $2"; fail=1; fi
}
for clip in "$@"; do
  for p in $PRESETS; do
    for lp in 2 4 6; do exact "$clip" "--preset $p --crf 32 --lp $lp"; done
    lagged "$clip" "--preset $p --crf 32 --lp 4"
  done
  exact "$clip" "--preset 8 --crf 35 --lp 4 --enable-overlays 1 --keyint 10"
  exact "$clip" "--preset 8 --crf 35 --lp 4 --tile-columns 1"
  exact "$clip" "--preset 9 --crf 35 --lp 4 --pred-struct 1"
done
# Upstream 997cac9c VBR is nondeterministic at lp > 1 (verified on a pristine build: repeated runs differ);
# check the VBR path single-threaded, where upstream is deterministic.
exact "$1" "--preset 8 --rc 1 --tbr 1500 --lp 1"
[[ $fail == 0 ]] && echo "PASS" || echo "FAIL"
exit $fail
