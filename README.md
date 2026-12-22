# MetalAV1

**An open-source AV1 encoder for Apple Silicon that uses the GPU (Metal) alongside the CPU (NEON) — built on SVT-AV1.**

Apple Silicon Macs can decode AV1 in hardware (M3/M4) but have no AV1 *encoder* — VideoToolbox offers H.264, HEVC and
ProRes only. MetalAV1 takes upstream [SVT-AV1](https://github.com/AOMediaCodec/SVT-AV1) (main, 997cac9c), keeps its rate
control, entropy coding and bitstream writer, and moves work that suits a GPU onto Metal compute shaders running in
unified memory next to the CPU encoder.

**The goal:** be the fastest AV1 encoder on a Mac *at equal quality* — e.g. SVT-AV1 preset 4 quality at ~1.5x its speed.
Speed is only counted if quality holds, measured as BD-rate against SVT-AV1's own speed/quality curve.

> **Status: early, experimental, honest.** It encodes valid AV1 today (every output is checked with `dav1d`). The first
> exact GPU offload — SVT-AV1's coarse motion search — gives **1.04–1.11x at preset 4 with bitstreams byte-identical
> to stock SVT-AV1**. The path to larger gains is mapped below and in [docs/ROADMAP.md](docs/ROADMAP.md).
> Contributions are very welcome.

---

## Where things stand (Apple M4, 1080p, all bitstreams verified with dav1d)

| Area | Result |
|---|---|
| **Exact GPU coarse motion search (default, P≤5)** | **P4 1.04–1.11x, P2 1.05x, bitstream byte-identical to CPU-only SVT-AV1** (0.00% BD-rate change) |
| Legacy approximate GPU ME (`METALAV1_ME_EXACT=0`) | P4 1.11–1.17x fps but +1.3–2% BD-rate → ~1.0x at equal quality (a different search from SVT's) |
| GPU inverse transform + reconstruction | Bit-exact vs SVT-AV1 C and dav1d NEON, all 19 transform sizes, 8/10-bit |
| GPU intra prediction (all 13 modes, edge filter/upsample) | Bit-exact vs SVT-AV1 C and NEON |
| Real-data decoder match | 860k+ operations captured from real encodes replayed on the GPU: **0 mismatches**; SVT recon == dav1d output |
| macOS input-path fix | SvtAv1EncApp's mmap reader stalled fast presets on macOS; buffered input is byte-identical and up to 2.5x faster at P12 (applies to upstream too) |

Full measurements, methodology and rejected ideas: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## How it works

```
               Apple Silicon unified memory (no copies between CPU and GPU)
 ┌──────────────────────────────┐        ┌───────────────────────────────────────┐
 │ CPU (NEON / DotProd / I8MM)  │        │ GPU (Metal compute)                   │
 │ SVT-AV1 997cac9c + MetalAV1  │◀──────▶│ exact HME window searches (pre-HME,   │
 │ hooks: SVT's ME control flow │        │ level 0), bit-identical to SVT        │
 │ mode decision, rate          │        │ intra / reconstruction kernels        │
 │ control, entropy coding,     │        │ (bit-exact, verified vs dav1d)        │
 │ loop filters, bitstream      │        │ lookahead analysis                    │
 └──────────────────────────────┘        └───────────────────────────────────────┘
```

SVT-AV1 is a git submodule pinned to upstream main at 997cac9c; MetalAV1's hooks are a small, `#ifdef METALAV1_ENABLE`-guarded patch in
[patches/svt-av1](patches/svt-av1) that CMake applies automatically. Design notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Requirements: Apple Silicon Mac, macOS with Xcode or Command Line Tools (incl. the Metal toolchain: `xcrun metal`),
CMake ≥ 3.20, Ninja, Python 3. For verification: `brew install ffmpeg dav1d`.

```bash
git clone --recurse-submodules https://github.com/DeadFrostt/MetalAV1.git
cd MetalAV1
SDK=$(xcrun --sdk macosx --show-sdk-path)
cmake -B build/metalav1 -S . -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_OSX_SYSROOT="$SDK"
cmake --build build/metalav1 -j
ctest --test-dir build/metalav1 --output-on-failure
```

Use Apple Clang explicitly — a Homebrew/Nix GCC earlier on `PATH` cannot build the Objective-C++ Metal code.

### Encode

`metalav1_enc` takes the same options as `SvtAv1EncApp`:

```bash
# GPU path (default)
./build/metalav1/bin/metalav1_enc -i input.y4m -b output.ivf --preset 4 --crf 30

# Same binary, CPU only (stock SVT-AV1 behaviour)
METALAV1_GPU=0 ./build/metalav1/bin/metalav1_enc -i input.y4m -b output.ivf --preset 4 --crf 30

# Any source via ffmpeg, then remux with the original audio
ffmpeg -i input.mp4 -map 0:v:0 -pix_fmt yuv420p -f yuv4mpegpipe -strict -1 - \
  | ./build/metalav1/bin/metalav1_enc -i stdin --preset 6 --crf 32 -b video.ivf
ffmpeg -i video.ivf -i input.mp4 -map 0:v -map 1:a -c copy output.mkv
```

Useful environment switches: `METALAV1_GPU=0|1`, `METALAV1_CDF_INHERIT=0|1` (entropy-context inheritance; with the GPU on it
is off from preset 8 up and decided per mini-GOP from TPL EOB density at presets 6–9, see `docs/BENCHMARKS.md` §9–11),
`METALAV1_ME_EOB_GATE=0` (do not gate the approximate Metal ME lane at P8–P9: by default it is skipped for mini-GOPs
where CDF inheritance stays on, which then run SVT's CPU ME with no Metal start-up), `METALAV1_STATS=1` (GPU timing summary), `METALAV1_ME_EXACT`
(unset: exact GPU HME at presets ≤ 5; `1`: at every preset; `0`: legacy approximate GPU ME + lookahead hints, which
change the bitstream), `METALAV1_HME_L1=1` (opt-in exact HME level-1 stage; off by default for encoder runs), `METALAV1_HME_ASYNC=1`
(experimental: enumerate the exact-HME searches on a worker thread instead of SVT's serial picture-decision thread),
`METALAV1_HME_VERIFY=1`
(diagnostic: recompute every GPU window search on the CPU and count mismatches), `METALAV1_HME_WAIT=1` (testing: wait
for the GPU instead of falling back to the CPU, so every miss is a misprediction), `METALAV1_CDEF_EXACT=1` (opt-in exact GPU CDEF strength search: identical output, currently slower —
see the roadmap), `METALAV1_ME_VERIFY=1` (diagnostic for the legacy approximate ME).

## Verifying and benchmarking

| What | Command |
|---|---|
| Unit + bit-exactness tests | `ctest --test-dir build/metalav1 --output-on-failure` |
| Exact GPU ME == CPU-only encode (needs test clips) | `scripts/verify_exact_me.sh` |
| Same check on any host, no Metal (CPU emulation of the GPU side) | `tools/host_emu/` (see its README) |
| Real-data decoder match (needs test clips + dav1d) | `scripts/verify_decoder_match.sh` |
| Speed vs BD-rate frontier, equal-quality speedup | `python3 scripts/frontier.py --help` (`scripts/run_frontier_p7.sh` for the standard sweep) |
| Interleaved A/B of encoder variants | `python3 scripts/ab_encoders.py --help` |
| GPU kernel micro-benchmarks | `metalav1_bench`, `metalav1_bench_recon`, `metalav1_bench_svt_me` in `build/metalav1/bin` |

Benchmarks use Xiph test clips (e.g. `park_joy`, `pedestrian_area`) as `.y4m` in `build/test_clips/` (not committed).
Rules we hold ourselves to: compare against optimized NEON, report wall-clock time, verify every bitstream with dav1d,
and never claim speed bought with quality.

## Roadmap (next few months)

1. **Bit-exact GPU motion search** — pre-HME, HME level 0 and HME level 1 run on the GPU, byte-identical (level 1
   via a second GPU stage planned from level-0 results); next: the integer full-pel search, temporal-filter ME, and
   moving job enumeration off the serial picture-decision thread so it also pays at P6+.
2. **More exact offloads** — TPL lookahead, loop-restoration statistics and CDEF search on the GPU (~8–10% of P4 CPU).
3. **Target:** P4-level quality at ~1.5x SVT P4 speed on a base M4; more on M4 Pro/Max.
4. **Longer term research** — GPU-resident encode pass (decision + prediction + transform + reconstruction on GPU,
   CPU keeps entropy coding). Building blocks exist and are bit-exact; decision quality is the open problem.

Details, results and rejected approaches: [docs/ROADMAP.md](docs/ROADMAP.md).

## Repository layout

```text
src/metal/        Metal compute kernels (ME, intra, inverse transform/recon, lookahead)
src/backend/      Objective-C++ Metal runtime, buffer pools, command queues, SVT ME pipeline
src/encoder/      CPU/NEON reference kernels, SVT reference shims, capture sink
include/metalav1/ Public headers and the C bridge used by the SVT-AV1 hooks
patches/svt-av1/  MetalAV1 integration hooks for SVT-AV1 997cac9c (auto-applied by CMake)
third_party/      SVT-AV1 submodule
tests/            Bit-exactness tests (CTest)
benchmarks/       Micro-benchmarks
scripts/, tools/  Frontier/BD-rate harness, A/B runner, PGO build, verification, generators
docs/             Architecture, roadmap, benchmark log
```

## Contributing

Issues and pull requests are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Good first areas: making GPU ME
bit-exact with SVT-AV1, M1/M2/M3 and Pro/Max measurements, and extending the verification harness.

## License

MetalAV1 is released under the **BSD 3-Clause Clear License** ([LICENSE](LICENSE)). SVT-AV1 (submodule) and the
patched SVT-AV1 sources remain under SVT-AV1's BSD 3-Clause Clear License and the Alliance for Open Media Patent
License 1.0. Code generated from SVT-AV1 (e.g. `src/metal/av1_inv_txfm_1d.h`) keeps its original attribution.
