# Contributing to MetalAV1

Thanks for your interest! MetalAV1 aims to be the fastest AV1 encoder on Apple Silicon **at equal quality**. Every
change is judged by measurements, so the rules below are mostly about keeping results honest and reproducible.

## Getting set up

```bash
git clone --recurse-submodules https://github.com/DeadFrostt/MetalAV1.git
cd MetalAV1
SDK=$(xcrun --sdk macosx --show-sdk-path)
cmake -B build/metalav1 -S . -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_OSX_SYSROOT="$SDK"
cmake --build build/metalav1 -j
ctest --test-dir build/metalav1 --output-on-failure
```

Always build with Apple Clang (`/usr/bin/clang`, `/usr/bin/clang++`) and the active macOS SDK.

## Ground rules

- **Correctness first.** Every GPU kernel needs an automated test that compares it bit-exactly against a CPU reference
  (scalar/NEON and, where one exists, SVT-AV1's own implementation). Cover 8-bit and 10-bit, odd strides, frame edges,
  extreme pixel values, batch size 1 and large batches, and repeated runs (determinism).
- **Normative code must be exact.** Anything a decoder reproduces (prediction, inverse transforms, reconstruction,
  loop filters) must match SVT-AV1 / dav1d bit for bit. `scripts/verify_decoder_match.sh` checks this on real data.
- **Determinism.** Same input + options ⇒ identical bitstream on every run. No timing-dependent CPU/GPU splits —
  except for *exact* offloads, where the GPU result is bit-identical to the CPU's (e.g. exact HME lets the CPU compute
  any search the GPU has not finished yet); those must be covered by an encode-equality test like
  `scripts/verify_exact_me.sh`.
  Searches use explicit tie-breaks (lower cost wins; ties prefer smaller `dy`, then smaller `dx`, unless matching an
  SVT-AV1 rule exactly).
- **Keep a CPU fallback.** Every Metal path must be switchable off at runtime (`METALAV1_GPU=0`).
- **Upstream isolation.** Changes inside `third_party/SVT-AV1` must be minimal and wrapped in
  `#ifdef METALAV1_ENABLE`. After editing there, run `scripts/sync_svt_patch.sh` and commit the updated
  `patches/svt-av1/*.patch` (the submodule itself stays pinned to upstream v4.3.1).
- **No placeholders.** Don't commit stub kernels or simulated acceleration.
- **Warnings.** Build cleanly with `-Wall -Wextra`.

## Performance claims

- Compare against optimized NEON/DotProd (SVT-AV1's own kernels), single- and multi-threaded — never only scalar C.
- Report wall-clock time (including dispatch and synchronization) as well as GPU kernel time; give medians and spread.
- For encoder changes, report **equal-quality speedup** from `scripts/frontier.py` (BD-rate vs the SVT-AV1 preset
  curve, 4 CRFs, every bitstream decoded by dav1d). Speed bought with quality doesn't count.
- Use buffered input (`--allow-mmap-file 0`, MetalAV1's default) on both arms of any comparison.
- Include hardware (chip, core/GPU counts, memory), macOS version and compiler with results; add verified results to
  `docs/BENCHMARKS.md`. If an idea doesn't pan out, record it under "Rejected Approaches" in `docs/ROADMAP.md` —
  negative results are valuable.

## Pull requests

- Keep PRs focused; describe what changed, how it was verified, and the measured effect.
- Run `ctest` (it includes `scripts/verify_decoder_match.sh` and `scripts/verify_exact_me.sh` when test clips exist)
  before opening the PR.
- Code style: C17/C++20 for C/C++, Objective-C++ with ARC for `.mm`, Metal Shading Language 3.1, Python 3 for scripts.

## Licensing

By contributing you agree that your contributions are licensed under the project's BSD 3-Clause Clear License.
Code derived from SVT-AV1 keeps SVT-AV1's license and the AOM Patent License; preserve existing attribution headers.
