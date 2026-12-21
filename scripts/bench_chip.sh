#!/usr/bin/env bash
# One-shot benchmark for one Apple Silicon machine (issues #3 and #4).
#
# 1. records the hardware/software (chip, P/E cores, GPU cores, memory, macOS, compilers),
# 2. runs the correctness suite (ctest, incl. exact-ME/CDEF encodes == CPU-only),
# 3. interleaved A/B (scripts/ab_encoders.py) of the exact GPU paths against CPU-only SVT-AV1 on the
#    same binary: exact HME stage 1 only, + HME level 1, + level 1 with off-thread enumeration.
#    Exact variants must print the same md5 as CPU-only; then fps ratio == equal-quality speedup,
# 4. optionally (FRONTIER=1) the full SVT P2-P8 frontier (scripts/run_frontier_p7.sh),
# 5. writes a Markdown report ready to paste into docs/BENCHMARKS.md (§7.5 table + details).
#
# Usage: scripts/bench_chip.sh            (needs build/metalav1 and build/test_clips/real_*_1080p.y4m)
#   ENC=path/to/metalav1_enc  PRESETS="4 6"  FRAMES=0 (0 = whole clip)  RUNS=3  CRF=30  FRONTIER=0
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
ENC="${ENC:-build/metalav1/bin/metalav1_enc}"
PRESETS="${PRESETS:-4 6}"
FRAMES="${FRAMES:-0}"
RUNS="${RUNS:-3}"
CRF="${CRF:-30}"
FRONTIER="${FRONTIER:-0}"
OUT="${OUT:-build/bench_chip/$(date +%Y%m%d-%H%M%S)}"
CLIPS=(build/test_clips/real_park_joy_1080p.y4m build/test_clips/real_pedestrian_1080p.y4m)

[[ "$(uname -s)" == Darwin ]] || { echo "macOS only"; exit 1; }
[[ -x "$ENC" ]] || { echo "missing $ENC (build first, see README)"; exit 1; }
for c in "${CLIPS[@]}"; do [[ -e "$c" ]] || { echo "missing $c (see README: Xiph clips as .y4m)"; exit 1; }; done
mkdir -p "$OUT"

# ---- 1. machine ----
chip="$(sysctl -n machdep.cpu.brand_string)"
pcores="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo '?')"
ecores="$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo 0)"
mem_gb="$(( $(sysctl -n hw.memsize) / 1073741824 ))"
gpu_cores="$(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Total Number of Cores/ {print $2; exit}')"
macos="$(sw_vers -productVersion) ($(sw_vers -buildVersion))"
cc="$(/usr/bin/clang --version | head -1)"
metal="$(xcrun -sdk macosx metal --version 2>/dev/null | head -1 || echo '?')"
commit="$(git rev-parse --short HEAD)$(git diff --quiet || echo '+dirty')"
power="$(pmset -g batt 2>/dev/null | grep -o "'.*'" | head -1 || true)"
echo "$chip | ${pcores}P+${ecores}E | GPU ${gpu_cores:-?} cores | ${mem_gb} GB | macOS $macos | $cc | commit $commit"

# ---- 2. correctness ----
ctest_status=PASS
if ! ctest --test-dir build/metalav1 --output-on-failure >"$OUT/ctest.log" 2>&1; then ctest_status=FAIL; fi
echo "ctest: $ctest_status (log: $OUT/ctest.log)"

# ---- 3. A/B ----
frames_arg=()
if [[ "$FRAMES" != 0 ]]; then frames_arg=(--frames "$FRAMES"); else
  # ab_encoders.py needs a frame count: use the shorter clip's length.
  n=$(python3 - "${CLIPS[@]}" <<'EOF'
import os, sys
def frames(p):
    with open(p, 'rb') as f:
        hdr = f.readline().decode()
        w = int([t for t in hdr.split() if t.startswith('W')][0][1:]); h = int([t for t in hdr.split() if t.startswith('H')][0][1:])
        first = f.tell(); line = f.readline(); fh = f.tell() - first
    return (os.path.getsize(p) - first) // (fh + w * h * 3 // 2)
print(min(frames(p) for p in sys.argv[1:]))
EOF
)
  frames_arg=(--frames "$n")
fi
# shellcheck disable=SC2086
python3 scripts/ab_encoders.py --presets $PRESETS "${frames_arg[@]}" --runs "$RUNS" --crf "$CRF" \
  --clips "${CLIPS[@]}" \
  --variant cpu="METALAV1_GPU=0 $ENC" \
  --variant hme_l0="METALAV1_ME_EXACT=1 METALAV1_HME_L1=0 $ENC" \
  --variant hme_l1="METALAV1_ME_EXACT=1 METALAV1_HME_L1=1 $ENC" \
  --variant hme_l1_async="METALAV1_ME_EXACT=1 METALAV1_HME_L1=1 METALAV1_HME_ASYNC=1 $ENC" | tee "$OUT/ab.txt"

# GPU stats for one encode per preset (hit rates, GPU ms/frame, level-1 readiness). Since Phase 11
# the exact HME level-1 stage is opt-in (METALAV1_HME_L1=1), so each variant asks for it explicitly.
for p in $PRESETS; do
  for v in "" "METALAV1_HME_L1=1" "METALAV1_HME_L1=1 METALAV1_HME_ASYNC=1"; do
    env METALAV1_ME_EXACT=1 METALAV1_STATS=1 $v "$ENC" -i "${CLIPS[0]}" -b "$OUT/stats.ivf" --preset "$p" \
      --crf "$CRF" -n 120 --progress 0 --allow-mmap-file 0 2>&1 >/dev/null | grep -a 'exact HME' |
      sed "s/^/P$p ${v:-L1-off sync}: /" >>"$OUT/stats.txt" || true
  done
done

# ---- 4. frontier ----
if [[ "$FRONTIER" == 1 ]]; then ENC="$ENC" scripts/run_frontier_p7.sh | tee "$OUT/frontier.txt"; fi

# ---- 5. report ----
python3 - "$OUT" <<EOF >"$OUT/report.md"
import re, sys, collections
out = sys.argv[1]
rows = collections.OrderedDict()
md5 = {}
for line in open(f"{out}/ab.txt"):
    m = re.match(r"(\S+)\s+P(\d+)\s+(\S+)\s+median\s+([\d.]+) fps\s+\(\s*([\d.]+)x\).*md5 (\S+)", line)
    if not m: continue
    clip, p, var, fps, ratio, h = m.groups()
    rows.setdefault((clip, p), {})[var] = (float(fps), float(ratio), h)
print("### $chip — ${pcores}P+${ecores}E CPU, ${gpu_cores:-?}-core GPU, ${mem_gb} GB")
print()
print("macOS $macos; $cc; $metal; commit \`$commit\`; ctest $ctest_status; CRF $CRF, $RUNS interleaved runs.")
print()
print("| Clip | Preset | CPU-only fps | Exact HME L0 | + L1 | + L1 async | Bitstreams |")
print("|---|---|---:|---:|---:|---:|---|")
for (clip, p), v in rows.items():
    cpu = v.get("cpu")
    def cell(name):
        if name not in v: return "—"
        fps, r, _ = v[name]
        return f"{fps:.1f} ({r:.3f}x)"
    same = all(x[2] == cpu[2] for x in v.values()) if cpu else False
    print(f"| {clip} | P{p} | {cpu[0]:.1f} | {cell('hme_l0')} | {cell('hme_l1')} | {cell('hme_l1_async')} | "
          f"{'identical' if same else '**DIFFER**'} |")
print()
print("GPU stats (120 frames, first clip):")
print()
print("\`\`\`")
try: print(open(f"{out}/stats.txt").read().rstrip())
except OSError: pass
print("\`\`\`")
EOF
echo
cat "$OUT/report.md"
echo
echo "Report: $OUT/report.md  (paste into docs/BENCHMARKS.md §7.5; attach $OUT to issue #3)"
