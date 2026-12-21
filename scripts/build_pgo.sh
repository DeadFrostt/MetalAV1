#!/usr/bin/env bash
# Build Apple Clang ThinLTO + PGO MetalAV1 encoder on Apple Silicon
# Exercises BOTH CPU (GPU=0) and default Metal GPU (GPU=1) paths across P2..P12 on real video
# so no hot paths get size-optimized (per SVT-AV1 MR !2254). The GPU arm runs the shipped defaults
# only: no METALAV1_BRAIN override (the brain is off by default at every preset since Phase 11;
# forcing it on trained the P6/P8 profile on brain-on code that default encodes never run).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SDK="$(xcrun --sdk macosx --show-sdk-path)"
GEN_DIR="${ROOT_DIR}/build/metalav1-pgo-gen"
USE_DIR="${ROOT_DIR}/build/metalav1-pgo"
PROF_DIR="${ROOT_DIR}/build/pgo-profiles"
MERGED_PROF="${PROF_DIR}/metalav1.profdata"

TRAIN_CLIP_1="${1:-${ROOT_DIR}/build/test_clips/real_pedestrian_1080p.y4m}"
TRAIN_CLIP_2="${2:-${ROOT_DIR}/build/test_clips/real_park_joy_1080p.y4m}"

mkdir -p "${PROF_DIR}"
rm -f "${PROF_DIR}"/*.profraw "${MERGED_PROF}"

echo "=== [PGO 1/3] Building instrumented ThinLTO binary (${GEN_DIR}) ==="
cmake -B "${GEN_DIR}" -S "${ROOT_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/clang \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
  -DCMAKE_OSX_SYSROOT="${SDK}" \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -mcpu=native -fprofile-instr-generate" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -mcpu=native -fprofile-instr-generate" \
  -DCMAKE_EXE_LINKER_FLAGS="-fprofile-instr-generate" \
  -DMETALAV1_ENABLE_TESTS=OFF -DMETALAV1_ENABLE_BENCHMARKS=OFF
cmake --build "${GEN_DIR}" -j 10

GEN_ENC="${GEN_DIR}/bin/metalav1_enc"
echo "=== [PGO 2/3] Collecting balanced CPU + Metal GPU profiles across P2..P12 ==="
for clip in "${TRAIN_CLIP_1}" "${TRAIN_CLIP_2}"; do
  [ -f "${clip}" ] || continue
  base="$(basename "${clip}" .y4m)"
  # Train slow AND fast presets (P8-P12 code paths differ a lot from P2-P6), CPU and GPU arms.
  # The GPU arm uses the shipped defaults (exact HME at P<=5, approximate ME lane at P8+ with the
  # TPL-EOB gates, brain off); QOS=1 matches the GPU arm of frontier.py.
  for p in 2 4 6 8 10 12; do
    nframes=$([ "$p" -eq 2 ] && echo 64 || echo 160)
    LLVM_PROFILE_FILE="${PROF_DIR}/${base}_p${p}_cpu.profraw" \
      METALAV1_GPU=0 METALAV1_QOS=0 "${GEN_ENC}" -i "${clip}" -n "${nframes}" -b /dev/null --preset "${p}" --crf 30 --progress 0 --allow-mmap-file 0 >/dev/null 2>&1
    LLVM_PROFILE_FILE="${PROF_DIR}/${base}_p${p}_gpu.profraw" \
      METALAV1_GPU=1 METALAV1_QOS=1 "${GEN_ENC}" -i "${clip}" -n "${nframes}" -b /dev/null --preset "${p}" --crf 30 --progress 0 --allow-mmap-file 0 >/dev/null 2>&1
  done
done

xcrun llvm-profdata merge -output="${MERGED_PROF}" "${PROF_DIR}"/*.profraw
echo "Merged PGO profile: $(ls -lh "${MERGED_PROF}")"

echo "=== [PGO 3/3] Building final ThinLTO + PGO MetalAV1 binary (${USE_DIR}) ==="
# Objects compiled against an older profile cannot be mixed with new ones (ThinLTO rejects
# conflicting 'ProfileSummary' module flags), and ninja does not track the .profdata contents,
# so the PGO-use build always starts clean.
rm -rf "${USE_DIR}"
cmake -B "${USE_DIR}" -S "${ROOT_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/clang \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
  -DCMAKE_OSX_SYSROOT="${SDK}" \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -mcpu=native -fprofile-instr-use=${MERGED_PROF} -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -mcpu=native -fprofile-instr-use=${MERGED_PROF} -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date" \
  -DMETALAV1_ENABLE_TESTS=OFF -DMETALAV1_ENABLE_BENCHMARKS=OFF
cmake --build "${USE_DIR}" -j 10

echo "=== DONE: ${USE_DIR}/bin/metalav1_enc ==="
