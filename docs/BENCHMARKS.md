# MetalAV1 Benchmarks

All numbers in this document were **actually executed and measured on Apple Silicon hardware** — no estimates or extrapolated projections.

## Test Hardware & Environment

| Property | Value |
|---|---|
| **SoC** | Apple M4 |
| **CPU** | 10 cores (4 Performance + 6 Efficiency), ARMv9.2-A (`NEON`, `DotProd`, `I8MM`, `CRC32`, `SME`/`SME2`) |
| **GPU** | Apple M4 10-core GPU, Metal 4, SIMD width = 32, 32 KiB max threadgroup memory |
| **Memory** | 16 GiB LPDDR5X Unified Memory |
| **OS / Kernel** | macOS 27.2.1 (Darwin 27.2.0, arm64) |
| **Compiler** | Apple Clang 21.0.0 (`clang-2100.3.25.1`), Metal compiler `32023.918` (`-O3 -std=metal3.1`) |
| **Upstream Base** | SVT-AV1 `v4.3.1` (`462771f8`, runtime ASM level: `up to neon_i8mm`) — historical runs below; the submodule is now pinned to upstream main `997cac9c` |

---

## Phase 0 — Upstream SVT-AV1 `v4.3.1` CPU Baseline

Built with Apple Clang (`RelWithDebInfo`, `-DSVT_AV1_LTO=OFF`, full `neon_i8mm` + `neon_dotprod`).

| Sequence | Resolution / Depth | Preset | CRF | Avg Speed (fps) | Wall (s) | User CPU (s) | Peak RSS |
|---|---|---|---|---:|---:|---:|---:|
| `synth_1080p_8bit` (120f) | 1920x1080 8-bit | 4 | 30 | 63.38 | 2.13 | 12.64 | 1.23 GiB |
| `synth_1080p_8bit` (120f) | 1920x1080 8-bit | 6 | 30 | 106.38 | 1.14 | 8.00 | 0.97 GiB |
| `synth_1080p_8bit` (120f) | 1920x1080 8-bit | 8 | 30 | 183.14 | 0.66 | 4.47 | 0.71 GiB |
| `synth_1080p_8bit` (120f) | 1920x1080 8-bit | 10 | 30 | 374.09 | 0.33 | 2.14 | 0.68 GiB |
| `synth_1080p_10bit` (120f) | 1920x1080 10-bit | 6 | 30 | 88.52 | 1.37 | 9.00 | 1.40 GiB |
| `synth_4k_8bit` (60f) | 3840x2160 8-bit | 6 | 30 | 25.84 | 2.36 | 16.28 | 2.35 GiB |
| `synth_4k_8bit` (60f) | 3840x2160 8-bit | 8 | 30 | 48.64 | 1.26 | 8.50 | 2.23 GiB |
| `motion_1080p_8bit` (120f, mandelbrot+noise) | 1920x1080 8-bit | 2 | 30 | 13.33 | 9.02 | 69.29 | 1.28 GiB |
| `motion_1080p_8bit` (120f, mandelbrot+noise) | 1920x1080 8-bit | 4 | 30 | 47.72 | 2.53 | 15.67 | 1.25 GiB |
| `motion_1080p_8bit` (120f, mandelbrot+noise) | 1920x1080 8-bit | 6 | 30 | 90.14 | 1.34 | 9.33 | 0.97 GiB |
| `motion_1080p_8bit` (120f, mandelbrot+noise) | 1920x1080 8-bit | 8 | 30 | 191.27 | 0.64 | 4.27 | 0.67 GiB |

---

## Phase 1 — CPU (ARM NEON + DotProd & Upstream SVT-AV1) vs. Metal Compute

Measured via `./build/metalav1/bin/metalav1_bench --warmup 3 --iters 15`.
All kernels verified **100% bit-exact** against Scalar, ARM NEON+DotProd, and upstream SVT-AV1 (`ctest`: 8/8 passing).

- **NEON 1T**: Single-threaded ARMv8.2-A NEON + DotProd (`vabdq_u8` + `vdotq_u32` 4-way horizontal search).
- **NEON MT**: Multi-threaded ARM NEON + DotProd across all **10 Apple M4 CPU cores** (persistent thread pool, zero spawn overhead).
- **SVT-AV1 MT**: Upstream SVT-AV1 `v4.3.1` `svt_sad_loop_kernel_neon_dotprod` directly linked and run across all **10 CPU cores**.
- **Metal Kernel**: Pure GPU hardware execution time (`GPUEndTime - GPUStartTime`).
- **Metal Wall**: Full end-to-end wall-clock time including command encoding, submission, and synchronization.

### 1.1 Main Kernel Results (Median ms, 15 iterations)

| Workload | NEON 1T (ms) | NEON MT (ms) | SVT-AV1 MT (ms) | Metal Kernel (ms) | Metal Wall (ms) | p95 (ms) | Speedup vs NEON MT | Speedup vs SVT MT | Throughput (GPix/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Batch SAD 64K x 16x16 (8-bit) | 0.59 | 0.24 | — | 0.43 | 0.73 | 1.68 | **0.32x** | — | 22.8 |
| Batch SAD 64K x 64x64 (8-bit) | 4.68 | 1.03 | — | 2.53 | 2.84 | 4.41 | **0.36x** | — | 94.5 |
| Batch SAD 64K x 16x16 (10-bit) | 1.69 | 0.66 | — | 0.82 | 1.12 | 1.67 | **0.59x** | — | 14.9 |
| Batch SSD 64K x 16x16 (10-bit) | 1.84 | 0.69 | — | 1.05 | 1.43 | 1.92 | **0.48x** | — | 11.7 |
| ME 1080p 16x16 R=8 (8-bit) | 6.20 | 1.37 | 1.30 | 1.06 | 1.34 | 1.98 | **1.02x** | **0.97x** | 442.7 |
| ME 1080p 16x16 R=16 (8-bit) | 23.26 | 5.07 | 4.65 | 3.25 | 3.54 | 4.24 | **1.43x** | **1.31x** | 633.2 |
| ME 1080p 32x32 R=16 (8-bit) | 20.91 | 4.35 | 4.24 | 2.92 | 3.21 | 4.18 | **1.35x** | **1.32x** | **687.3** |
| ME 1080p 64x64 R=16 (8-bit) | 22.04 | 4.19 | 4.02 | 4.13 | 4.41 | 5.69 | **0.95x** | **0.91x** | 485.8 |
| ME 4K 16x16 R=16 (8-bit) | 147.95 | 24.86 | 18.83 | 13.14 | 13.46 | 15.73 | **1.85x** | **1.40x** | 671.1 |
| ME 4K 64x64 R=16 (8-bit) | 95.45 | 17.28 | 16.75 | 17.23 | 17.55 | 19.15 | **0.98x** | **0.95x** | 503.2 |
| **ME 1080p 16x16 R=16 (10-bit)** | 47.34 | 9.47 | — | 3.30 | **3.64** | 6.36 | **2.60x** | — | 616.3 |
| **ME 4K 16x16 R=16 (10-bit)** | 192.42 | 35.75 | — | 13.35 | **13.67** | 16.67 | **2.61x** | — | 660.6 |
| **SVT-SB64 85-Part 1080p R=16 (8-bit)** | 68.39 | 13.80 | — | 3.96 | **4.24** | 5.50 | **3.25x** | — | 504.8 |
| **SVT-SB64 85-Part 4K R=16 (8-bit)** | 364.72 | 62.09 | — | 16.62 | **16.95** | 18.59 | **3.66x** | — | 521.2 |
| HME 2-Lvl 1080p 16x16 R=32eq (8-bit) | 10.76 | 2.35 | — | 2.00 | 2.29 | 4.26 | **1.03x** | — | 317.4 |
| HME 2-Lvl 4K 16x16 R=32eq (8-bit) | 55.38 | 11.03 | — | 7.99 | 8.26 | 9.12 | **1.33x** | — | 354.7 |
| Async 4-Frame 1080p 16x16 R=16 (per-f) | — | 5.43 | 4.75 | 5.67 | **3.33** | 3.83 | **1.63x** | **1.43x** | 673.8 |

### 1.2 Hybrid Concurrent CPU + GPU Split (60% Metal / 40% 10-Core NEON MT)

| Workload | NEON MT (ms) | Metal Wall (ms) | Hybrid Wall (ms) | Hybrid vs NEON MT | Hybrid vs Metal | Effective Throughput |
|---|---:|---:|---:|---:|---:|---:|
| ME 1080p 16x16 R=16 (8-bit) | 5.07 | 3.54 | **2.16** | **2.35x** | 1.64x | **1,038 GPix/s** |
| ME 4K 16x16 R=16 (8-bit) | 24.86 | 13.46 | **10.49** | **2.37x** | 1.28x | **861 GPix/s** |

### 1.3 Kernel Optimization Progression on Apple M4 (`ME 4K 16x16 R=16 8-bit` / `SVT-SB64 4K R=16`)

| Iteration | Optimization | 4K 16x16 R=16 Wall (GPix/s) | SVT-SB64 85-Part 4K Wall (vs NEON MT) |
|---|---|---:|---:|
| **v1** | Static 20 KiB TG memory + scalar byte `absdiff` | 48.66 ms (185.6 GPix/s) | 49.70 ms (1.23x) |
| **v2** | Exact dynamic TG SRAM + 4-way horizontal `uchar4`/`ushort4` sliding window | 37.29 ms (242.2 GPix/s) | 32.53 ms (1.90x) |
| **v3** | **Exact-integer IEEE-754 FP16 (`half4`) dual-issue ALU** (max 8 terms = 2,040 ≤ 2,048, folded to `float4`) | **13.46 ms (671.1 GPix/s)** | **16.95 ms (3.66x)** |

---

## Key Conclusions from Phase 1 Measurements

1. **FP16 Exact-Integer ALU Breakthrough on Apple Silicon:** Apple M4 GPUs lack native 8-bit SIMD ALU ops (`uchar4` arithmetic scalarizes), but execute `half4` at dual-issue ~3.6 TFLOPS. Widening pixels once into `half` threadgroup SRAM and summing `<= 8` terms per `half4` lane (`max 8 * 255 = 2,040 <= 2,048`) before folding into `float4` delivers **3.6x higher GPU throughput** with **100% bit-exact integer equivalence**.
2. **Phase 1 PoC Success Criteria Met:**
   - **SVT-AV1 64x64 85-Partition Open-Loop ME:** **3.25x** (1080p) and **3.66x** (4K) wall-clock speedup over 10-core Apple M4 NEON!
   - **10-bit Motion Estimation:** **2.60x–2.61x** wall-clock speedup over 10-core Apple M4 NEON (13–14x over 1T NEON)!
   - **8-bit Full-Frame ME (16x16/32x32 R=16):** **1.31x–1.43x** faster than 10-core upstream SVT-AV1 `svt_sad_loop_kernel_neon_dotprod` on GPU alone (while freeing all 10 CPU cores for Mode Decision!), and **2.35x–2.37x** faster in concurrent Hybrid CPU+GPU mode (~1.04 TPix/s!).
3. **Do NOT Offload Single-Pass SAD/SSD:** Isolated `Batch SAD` / `Batch SSD` (arithmetic intensity = 0.5 ops/byte) is **0.32x–0.59x** slower on Metal than 10-core CPU NEON because Apple M4's CPU L2/SLC cache serves single-pass streaming reads faster than GPU dispatch + DRAM traversal. GPU offload must focus strictly on **high data-reuse compute** (block matching, multi-partition ME, HME, TPL, restoration search).
4. **Memory Pool Reuse Verified:** Steady-state execution hit **247 pool hits / 35 total allocations** (0 per-iteration allocations).

---

## Phase 2 & Phase 3 — End-to-End Integrated AV1 Encoder (`metalav1_enc`) on Apple M4

Measured via `python3 scripts/bench_e2e.py --repeats 3` comparing `METALAV1_GPU=0` (stock CPU NEON+DotProd+I8MM) vs. `METALAV1_GPU=1` (asynchronous multi-frame Metal HME + 85-partition 64x64 open-loop ME with LRU unified-memory plane cache) on the **exact same binary** (`build/metalav1/bin/metalav1_enc`, Apple M4 10-core CPU / 10-core GPU).

Every encoded `.ivf` bitstream was independently decoded with `ffmpeg -c:v libdav1d` (**7/7 PASS, 0 decode errors**).

### 2.1 End-to-End Throughput, CPU Savings & Visual Quality (3-Run Median, CRF 30)

| Workload | CPU FPS | GPU FPS | Wall Speedup | CPU User (s) | GPU User (s) | GPU Kern (ms/f) | ΔPSNR (dB) | ΔSSIM | ΔBitrate | `dav1d` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1080p Motion 8-bit P2 *(adaptive shrink)* | 13.13 | **13.75** | **1.05x** | 68.85 | **62.64** (-9.0%) | 9.67 | -0.016 | -0.00000 | +0.93% | PASS |
| 1080p Motion 8-bit P2 *(full window)* | 13.21 | 13.00 | 0.98x | 68.74 | **64.77** (-5.8%) | 13.68 | -0.010 | +0.00000 | +0.55% | PASS |
| 1080p Motion 8-bit P3 *(full window)* | 22.69 | 20.85 | 0.92x | 38.26 | 38.15 | 13.26 | **+0.034** | **+0.00005** | **-0.58%** | PASS |
| 1080p Motion 8-bit P4 *(full window)* | 47.74 | 46.27 | 0.97x | 16.69 | **15.02** (-10.0%) | 10.81 | +0.003 | +0.00001 | +0.87% | PASS |
| 1080p Motion 8-bit P6 *(full window)* | 89.45 | 87.82 | 0.98x | 9.35 | **8.98** (-4.0%) | 2.84 | +0.058 | +0.00009 | +0.93% | PASS |
| 1080p Synth 10-bit P6 *(full window)* | 82.89 | 80.24 | 0.97x | 8.95 | **8.77** (-2.0%) | 3.05 | +0.018 | -0.00001 | +3.86% | PASS |
| 4K Synth 8-bit P4 *(full window)* | 16.85 | 13.47 | 0.80x | 24.76 | 24.53 | 36.88 | -0.020 | -0.00007 | +3.50% | PASS |
| 4K Synth 8-bit P6 *(full window)* | 26.24 | 22.98 | 0.88x | 16.19 | 16.43 | 10.88 | -0.024 | -0.00009 | +6.04% | PASS |

- **4-Point RD Curve BD-Rate (1080p Motion Preset 4, CRF 24 / 30 / 36 / 42):** **`+0.517%`** (PSNR-based).
- **Plane Cache Hit Rate:** `70.1%–85.7%` (average upload overhead `0.18–0.26 ms` at 1080p, `0.82 ms` at 4K).
- **Verified CPU Stage Profile (`sample` 1 ms, 1080p Motion Preset 2):**
  - `svt_aom_motion_estimation_kernel` active CPU samples dropped from **7,353 (15.7%) -> 1,772 (4.2%)** (**-75.9% CPU ME eliminated**; remaining 4.2% is `TASK_TFME` temporal filtering ME + candidate packing).

### 2.2 Honest Diagnosis: Why Phase 2+3 Alone Yields 0.80x–1.05x on Base M4 (and How Phase 4 Breaks Through)

1. **Asymmetric Workload (CPU Early-Exit vs. GPU Uniform Search):** In Phase 1 (identical exhaustive search), Metal beat 10-core NEON by **3.66x**. Inside real SVT-AV1, CPU ME uses per-SB `me_8x8_cost_var` shrinking (cutting most SBs down to `8x3 = 24` candidates) and `pre-HME`, whereas our uniform GPU kernel still searched full `17x9`–`25x17` windows across all unpruned refs — saturating the 10-core base M4 GPU at 4K P4 (`36.88 ms/frame`).
2. **Amdahl's Law Ceiling of Open-Loop ME Alone:** Even with `-75.9%` of ME CPU eliminated, open-loop ME is only `~12–15%` of total SVT-AV1 CPU time on Apple M4; `ModeDecision` (`75.7%`), `Restoration` (`10.4%`), `CDEF` (`4.7%`), and `TPL` (`3.2%–9.1%`) now account for **>94% of remaining CPU time**.
3. **Synthetic High-Speed Motion (`testsrc2` +3.5%–6.0% bitrate):** SVT-AV1's CPU `pre-HME` catches fast >64 px/frame horizontal/vertical bar motion; adding GPU `pre-HME` + `me_8x8_cost_var` shrinking will close both the 4K GPU latency gap and the synthetic bitrate gap.
4. **Clear Path to 1.5x–2.5x+ End-to-End:** Phase 4 must offload **TPL (`9%`) + Loop Restoration Wiener/SGR (`8–10%`) + CDEF (`3–5%`) + TFME (`~3%`)** onto the GPU alongside ME, AND feed GPU-computed **subpel/SATD/partition priors** into `ModeDecision` (`75.7%` of CPU).

---

## Phase 4.0 / 4.1 / 4.2 — Real Xiph 1080p Video, P/E QoS Scheduling, Chunked VOD & `VTMotionEstimationSession` Probe

### 4.1 `VTMotionEstimationSession` (macOS 26+ Public API) Hardware Probe on Apple M4 (`tools/probe_vt_me.mm`)

| Config | Output Buffer (`'2C0h'` fp16 MV) | Wall Time (ms/f) | Throughput | CPU (user+sys) | Shift Recovery |
|---|---|---:|---:|---:|---|
| 1080p 8-bit 16x16 fast | 120×68 (`__fp16` × 2) | **1.335 ms** | **748.9 fps** | 0.126 ms | `(+23,-17)` → `(+24,-16)` |
| 1080p 8-bit 16x16 multipass | 120×68 (`__fp16` × 2) | **1.792 ms** | **558.1 fps** | 0.144 ms | `(+85,-40)` → `(+84,-40)` |
| 1080p 10-bit 16x16 fast | 120×68 (`__fp16` × 2) | **1.464 ms** | **683.1 fps** | 0.145 ms | `(+23,-17)` → `(+24,-16)` |
| 1080p 8-bit 4x4 fast | 480×272 (`__fp16` × 2) | 18.835 ms | 53.1 fps | 1.328 ms | `(+23,-17)` → `(+23,-17)` |
| 4K 8-bit 16x16 fast | 240×135 (`__fp16` × 2) | **5.258 ms** | **190.2 fps** | 0.260 ms | `(+45,-30)` → `(+48,-32)` |
| 4K 8-bit 16x16 multipass | 240×135 (`__fp16` × 2) | **6.792 ms** | **147.2 fps** | 0.224 ms | `(+85,-40)` → `(+84,-40)` |
| 4K 8-bit 4x4 fast | Unsupported (`-12902`) | — | — | — | — |

- **Native pure-luma input supported:** `kCVPixelFormatType_OneComponent8` (`L008`) & `L010` (zero chroma copy).
- **Critical M4 Contention Finding (`METALAV1_VT_ME=1`):** When invoked concurrently alongside our Metal `svt_me_sb64_multip_u8` kernel on M4, `avg_gpu_kernel` inflated **4.4x** (`7.01 ms -> 31.07 ms` at 1080p), proving `VTMotionEstimationSession` contends for Apple M4's GPU compute pipeline rather than executing solely on an isolated ANE. Kept opt-in (`METALAV1_VT_ME=1`) while native Metal HME+ME remains the faster default (`62.8` vs `59.8 fps`, better PSNR & bitrate).

### 4.2 Real 375-Frame Xiph 1080p (`pedestrian_area_1080p25.y4m`) — 3-Run Warm Median (CRF 30)

| Preset | Upstream CPU (`GPU=0, QOS=0`) | MetalAV1 1× (`GPU=1, QOS=1`) | Speedup (1×) | CPU Time Saved | MetalAV1 VOD (`tools/metalav1_vod.py`) | Speedup (VOD) | ΔPSNR (1×) | ΔBitrate (1×) | `dav1d` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **P4** | 59.11 fps | **65.22 fps** | **1.10x** | **-16.0%** | **65.38 fps** (`3w×lp2`) | **1.11x** | **+0.012 dB** | +1.45% | PASS |
| **P6** | 91.00 fps | 88.97 fps | 0.98x | **-10.2%** | **92.27 fps** (`4w×lp2`) | **1.01x** | **+0.007 dB** | +0.31% | PASS |

- **4-Point Real-Video RD Curve BD-Rate (1080p `pedestrian_area` P4, CRF 24 / 30 / 36 / 42):** **`+1.153%`**.

---

## Phase 4.2B — Post-Review Fixes (ThinLTO, Exact SVT ME Contract, Speed-vs-BD Frontier & M4 SME2 Wiener Benchmark)

Following independent code reviews, we fixed ME contract parity (reading `svt_aom_sig_deriv_me` directly in `pd_process.c`, normalizing edge-SB `zz_sad`, guarding mixed HME-level pruning, expanding `CommandQueue` to 24 slots, fixing `--vt-me` default in `metalav1_vod.py`, and fixing disjoint BD-rate NaN handling), enabled Apple Clang **ThinLTO (`SVT_AV1_LTO=ON`) + `-mcpu=native`** on both CPU and MetalAV1 arms, and ran two critical empirical gates on real 375-frame Xiph 1080p (`pedestrian_area_1080p25.y4m`):

### 4.3 Honest ThinLTO + Exact ME Contract Parity (Real 375f Xiph 1080p, 3-Run Median, CRF 30)

| Preset | CPU ThinLTO FPS | MetalAV1 ThinLTO FPS | Wall Speedup | CPU Saved | GPU Kern (ms/f) | ΔPSNR | ΔBitrate | `dav1d` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **P4** | 57.66 | **61.93** | **1.07x** | **-15.6%** | 7.69 ms | +0.008 dB | +1.54% | PASS |
| **P6** | 83.93 | **85.05** | **1.01x** | **-9.2%** | 3.07 ms | +0.003 dB | +0.12% | PASS |

### 4.4 4-CRF Speed-vs-BD-Rate Frontier & Quality-Buying Oracle (Real 375f Xiph 1080p, CRF 24/30/36/42)

| Config | 4-CRF Median FPS | Speed vs CPU P4 | PSNR BD-Rate vs CPU P4 |
|---|---:|---:|---:|
| CPU ThinLTO P2 | 12.86 fps | 0.23x | **-20.310%** |
| CPU ThinLTO P4 *(anchor)* | 56.61 fps | 1.00x | +0.000% |
| **MetalAV1 P4 (exact ME + QoS)** | **61.52 fps** | **1.09x** | **+0.737%** *(down from +1.153%!)* |
| CPU ThinLTO P6 | 82.15 fps | 1.45x | +13.524% |
| CPU ThinLTO P6 + `--enable-tf 2` *(Oracle)* | 82.11 fps | 1.45x | +15.989% *(worse on sharp natural video)* |

### 4.5 Real Apple M4 SME2 (`SMOPA` int16→int32) Wiener `compute_stats` Microbenchmark (`tools/bench_sme2_wiener.c`)

Compiled with `-mcpu=apple-m4` (confirmed `SME_I16I32=1`, `FEAT_SME_I16I64=1`, `SVL=64 B` on M4), verified **100% bit-exact** (`M_err=0, H_err=0` across all 2,450 64-bit outputs on a `256×256` RU, `win=7`):

| Implementation (1 M4 P-Core, 256×256 RU, win=7) | Latency (ms/RU) | Speedup | Notes |
|---|---:|---:|---|
| Upstream SVT-AV1 `svt_av1_compute_stats_neon` | **0.2131 ms** | 1.00x | Exploits 2D shift-invariance (Toeplitz diagonals) |
| MetalAV1 SME2 `svmopa_za32_s16_m` (49×49 Gram) | 1.2650 ms | **0.17x (5.9x slower)** | Dense 49-col packing + 25x redundant non-Toeplitz ops; **rejected** |

---

## Phase 4.5 — Fused Metal GPU Lookahead Brain (`gpu_lookahead_brain.metal`) on Two Real Xiph 1080p Clips

Fused `svt_gpu_brain_u8` executes inside the exact same Metal command buffer immediately after 85-partition ME (~0.12 ms/frame at 1080p, 8 KiB/frame compact features: 64→32/32→16/16→8 split gains, MV spatial spread, luma variance, and Sobel directional edge anisotropy). Temporal-importance-weighted hooks protect `I_SLICE` and base layer `T0` completely while accelerating `PD_PASS_0` RDOQ, SB depth pruning, and NSQ pruning on coherent/leaf blocks.

### 4.6 Calibrated Multi-Clip Results (Honest ThinLTO, Preset 4, 3-Run CRF 30 Median + 4-CRF BD-Rate)

| Real 1080p Xiph Clip | Mode | CRF30 3-Run FPS | Wall Speedup | CPU Saved | PSNR BD-Rate | dB-SSIM BD-Rate | `dav1d` |
|---|---|---:|---:|---:|---:|---:|---|
| `pedestrian_area` (375f) | Stock CPU ThinLTO | 51.63 fps | 1.00x | — | +0.000% | +0.000% | PASS |
| `pedestrian_area` (375f) | MetalAV1 ME-Only (`BRAIN=0`) | 51.08 fps | 0.99x | -12.5% | +0.730% | +0.951% | PASS |
| `pedestrian_area` (375f) | **MetalAV1 GPU Brain Default (`0x07`)** | **58.83 fps** | **1.14x (+13.9%)** | **-17.4%** | **+1.261%** | **+1.427%** | **PASS** |
| `pedestrian_area` (375f) | MetalAV1 GPU Brain Fast (`0x17`) | **60.17 fps** | **1.17x (+16.5%)** | **-17.9%** | +1.320% | +1.500% | PASS |
| `park_joy` (250f, held-out) | Stock CPU ThinLTO | 39.43 fps | 1.00x | — | +0.000% | +0.000% | PASS |
| `park_joy` (250f, held-out) | MetalAV1 ME-Only (`BRAIN=0`) | 42.63 fps | 1.08x | -16.5% | **+0.249%** | **+0.149%** | PASS |
| `park_joy` (250f, held-out) | **MetalAV1 GPU Brain Default (`0x07`)** | **45.61 fps** | **1.16x (+15.7%)** | **-21.1%** | **+0.897%** | **+0.963%** | **PASS** |
| `park_joy` (250f, held-out) | MetalAV1 GPU Brain Fast (`0x17`) | **46.07 fps** | **1.17x (+16.8%)** | **-21.8%** | +1.658% | +1.512% | PASS |

- **Preset 2 CRF 30 (Brain L1):** `park_joy` hit **`1.17x` (`-17.5%` CPU)** and `pedestrian` hit **`1.08x` (`-8.3%` CPU)**, both `libdav1d` PASS.
- **Pareto Efficiency:** On held-out `park_joy`, GPU Brain Default (`0x07`) trades **`+0.90%` BD-rate for `+15.7%` end-to-end speedup (`5.7%` BD-rate per 1.0x speed)** — **>5× more efficient on the speed-vs-quality frontier** than stepping SVT-AV1 presets (`P4 → P6`: `+13.5%` BD-rate for `+45%` speed = `30%` BD-rate per 1.0x).

---

## Phase 4.5B — Option 1: GPU Lookahead Brain V2 + 4K Adaptive `max-8×8-SAD` GPU ME + Apple Clang ThinLTO+PGO

Upgrades verified on Apple M4:
1. **4K Adaptive `max-8×8-SAD` GPU ME** (`svt_open_loop_me.metal`): evaluates all 64 8×8 blocks at the HME center and shrinks search windows ONLY when `max(8×8 SAD)` is low (eliminating the earlier `testsrc2` partial-SB trap). Cut 4K P4 GPU time **-34% (`36.88 → 24.29 ms`)** and cut 4K P6 bitrate delta from `+6.04%` → **`+0.95%`**.
2. **GPU Brain V2** (`gpu_lookahead_brain.metal`): fused 4×4 Walsh-Hadamard SATD for full-pel Inter, 4-direction Half-Pel Inter (`subpel_gain_pct`), open-loop Intra `min(DC, H, V)`, and multi-ref dominance margin. Ablation confirmed **`bit5` (Subpel-SATD half-pel cap)** as the top V2 addition → new default `METALAV1_BRAIN_MASK=0x27` (`0x37` adds trial-RDOQ).
3. **Apple Clang ThinLTO + PGO** (`scripts/build_pgo.sh`): trained across P2/P4/P6 on both CPU & GPU paths (`build/metalav1-pgo/bin/metalav1_enc`).

### 4.7 Verified Multi-Clip + 4K Results (3-Run Warm Medians, CRF 30 + 4-CRF BD-Rate, All `libdav1d` PASS)

| Clip | Config | FPS (3-Run Median) | vs LTO CPU | vs PGO CPU | CPU Saved | GPU ms | PSNR BD-Rate | dB-SSIM BD-Rate | `dav1d` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `park_joy` (250f, P4) | Stock CPU (ThinLTO) | 37.09 fps | 1.00x | — | — | 0.00 | +0.000% | +0.000% | PASS |
| `park_joy` (250f, P4) | Stock CPU (ThinLTO+PGO) | 39.75 fps | 1.07x | 1.00x | -3.6% | 0.00 | +0.000% | +0.000% | PASS |
| `park_joy` (250f, P4) | **MetalAV1 V2+PGO (`0x27`)** | **43.79 fps** | **1.18x** | **1.10x** | **-22.0%** | 7.37 | +1.192% | +1.252% | PASS |
| `park_joy` (250f, P4) | **MetalAV1 V2+PGO Fast (`0x37`)** | **45.99 fps** | **1.24x** | **1.16x** | **-23.6%** | 7.31 | +1.970% | +1.848% | PASS |
| `pedestrian` (375f, P4, interleaved) | Stock CPU (ThinLTO) | 51.68 fps | 1.00x | — | — | 0.00 | +0.000% | +0.000% | PASS |
| `pedestrian` (375f, P4, interleaved) | Stock CPU (ThinLTO+PGO) | 51.79 fps | 1.00x | 1.00x | -0.6% | 0.00 | +0.000% | +0.000% | PASS |
| `pedestrian` (375f, P4, interleaved) | **MetalAV1 V2+PGO (`0x27`)** | **56.54 fps** | **1.09x** | **1.09x** | **-17.7%** | 7.45 | +1.652% | +1.615% | PASS |
| `pedestrian` (375f, P4, interleaved) | **MetalAV1 V2+PGO Fast (`0x37`)** | **57.91 fps** | **1.12x** | **1.12x** | **-17.6%** | 7.53 | +1.655% | +1.569% | PASS |
| `synth_4k` (60f, P4) | LTO CPU / PGO CPU / **V2+PGO** | 16.61 / 16.88 / **16.37 fps** | **0.99x** *(was 0.80x)* | 0.97x | -11.8% | **24.29** *(was 36.88)* | — | — | PASS |
| `synth_4k` (60f, P6) | LTO CPU / PGO CPU / **V2+PGO** | 25.89 / 25.81 / **24.43 fps** | **0.94x** *(was 0.88x)* | 0.95x | -2.5% | 10.82 | *(ΔBR +0.95%, was +6.04%)* | — | PASS |






---

## Phase 6.0 — Speed-vs-BD-Rate Frontier, Chunked VOD & GPU Reconstruction Core (2026-12-05)

**Hardware / software:** Apple M4 (10-core CPU 4P+6E, 10-core GPU, 16 GB), macOS 27.2.1, Apple clang 21.0.0 (clang-2100.3.25.1), encoder `build/metalav1-pgo/bin/metalav1_enc` (ThinLTO + PGO; PGO trained on P2/P4/P6 only), commit: uncommitted working tree. Decode check: `dav1d` 1.x CLI + `ffmpeg` 9.1 libdav1d (Homebrew).

**Method (`scripts/frontier.py`, `scripts/run_frontier_sweep.sh`):** 4 CRFs (24/30/36/42); fps = frames / wall clock from process start to bitstream on disk (includes startup and, for VOD, chunk concat); median over CRFs. Every bitstream decoded by standalone `dav1d` with an exact frame-count check (**all 112 encodes PASS**). BD-rate (cubic, PSNR-Y) vs SVT P4. Pareto = no other config is both faster and lower BD-rate.

### 6.1 `park_joy` 1080p50, 250 frames (3 timing repeats per CRF)

| Config | fps | Speed vs P4 | Cores busy | BD PSNR-Y | BD XPSNR-Y | Pareto |
|---|---:|---:|---:|---:|---:|---|
| SVT P2 | 9.55 | 0.24x | 8.2 | -13.59% | -13.40% | yes |
| Chunked P4 (3 workers × lp4) | 37.76 | 0.95x | 8.5 | +1.21% | +2.06% | |
| SVT P4 (anchor) | 39.70 | 1.00x | 7.9 | 0.00% | 0.00% | yes |
| **MetalAV1 P4 (GPU ME + brain)** | **45.20** | **1.14x** | 7.3 | **+1.25%** | +1.67% | **yes** |
| SVT P6 | 66.69 | 1.68x | 7.4 | +10.37% | +10.12% | yes |
| MetalAV1 P8 | 101.54 | 2.56x | 6.9 | +15.96% | +13.88% | |
| SVT P8 | 104.91 | 2.64x | 7.8 | +15.34% | +12.28% | yes |
| Chunked P8 (4 × lp3) | 109.36 | 2.75x | 8.5 | +17.71% | +15.19% | yes |
| Chunked P10 (4 × lp3) | 158.57 | 3.99x | 7.0 | +34.42% | +27.16% | |
| SVT P10 | 187.92 | 4.73x | 7.3 | +33.08% | +24.44% | yes |
| SVT P12 | 191.91 | 4.83x | 7.1 | +39.46% | +31.63% | yes |
| Chunked P12 (2 × lp5) | 194.00 | 4.89x | 7.3 | +40.03% | +32.58% | yes |

### 6.2 `pedestrian_area` 1080p25, 375 frames (1 timing repeat per CRF)

| Config | fps | Speed vs P4 | Cores busy | BD PSNR-Y | Pareto |
|---|---:|---:|---:|---:|---|
| SVT P2 | 13.47 | 0.23x | 8.6 | -20.67% | yes |
| SVT P4 (anchor) | 58.84 | 1.00x | 8.4 | 0.00% | yes |
| Chunked P4 (3 × lp4) | 61.46 | 1.04x | 9.0 | +2.14% | |
| **MetalAV1 P4** | **63.38** | **1.08x** | 7.8 | **+1.79%** | **yes** |
| SVT P6 | 87.76 | 1.49x | 7.9 | +12.84% | yes |
| SVT P8 | 125.24 | 2.13x | 5.4 | +42.17% | yes |
| MetalAV1 P8 | 125.69 | 2.14x | 4.8 | +43.25% | yes |
| SVT P10 | 196.01 | 3.33x | 4.6 | +104.28% | |
| Chunked P8 (4 × lp3) | 198.67 | 3.38x | 8.2 | +44.96% | yes |
| SVT P12 | 200.02 | 3.40x | 4.4 | +131.82% | |
| **Chunked P10 (4 × lp3)** | **356.71** | **6.06x** | 7.8 | +111.73% | **yes** |
| Chunked P12 (4 × lp3) | 377.45 | 6.42x | 7.7 | +143.07% | yes |

**Takeaways:**
- The existing GPU path is a real Pareto point at P4 (+8–14% speed for +1.25–1.8% BD-rate) but gives nothing at P8.
- Single-process SVT-AV1 tops out at **~190–200 fps 1080p** (P10/P12). On `pedestrian` the fast presets use only **4.4–4.6 of 10 cores**; GOP-aligned chunking (`--align 64`) lifts P10 to **357 fps (1.82x)** and P8 to 199 fps (1.59x) at ~+3–7% BD-rate cost. On `park_joy` (8.5 cores already busy, 250 frames) chunking is neutral or negative.
- P12 is rarely worth it over P10 (≤2% faster for +6–28% BD-rate).

### 6.3 GPU reconstruction core: normative AV1 inverse transform + recon (`metalav1_bench_recon`)

One 1920×1088 luma plane, `--iters 15 --warmup 3`, all outputs verified bit-exact vs SVT-AV1 NEON (8-bit = dav1d NEON inverse transform). CPU = SVT-AV1's shipped NEON kernels.

| Bit depth | Tx mix | Blocks | NEON 1T (ms) | NEON 10T (ms) | Metal kernel (ms) | Metal wall (ms, p95) | Wall vs NEON 10T |
|---|---|---:|---:|---:|---:|---:|---:|
| 8 | all 4x4 | 130,560 | 2.080 | 0.569 | 0.783 | 1.406 (5.583) | 0.40x |
| 8 | all 8x8 | 32,640 | 0.924 | 0.310 | 0.457 | 1.030 (1.672) | 0.30x |
| 8 | all 16x16 | 8,160 | 0.809 | 0.261 | 0.513 | 0.867 (1.866) | 0.30x |
| 8 | all 32x32 | 2,040 | 0.869 | 0.279 | 0.503 | 0.847 (1.755) | 0.33x |
| 8 | all 64x64 | 510 | 0.647 | 0.226 | 1.340 | 1.810 (2.603) | 0.12x |
| 8 | mixed | 28,830 | 0.988 | 0.505 | 0.626 | 1.229 (2.842) | 0.41x |
| 10 | mixed | 28,878 | 1.728 | 1.067 | 0.620 | 1.249 (1.888) | 0.85x |

Verdict: bit-exact, but **not a standalone offload win** (see ROADMAP Rejected Approaches). Inverse transform is ~1 ms/frame on one NEON core; its GPU value is only as a stage inside a GPU-resident pipeline that never round-trips to the CPU.

### 6.4 GPU reconstruction core after Phase 6.3 optimisations (same benchmark, `metalav1_bench_recon`)

Changes: 32-bit butterflies, per-TxSize function-constant pipelines, padded threadgroup rows, coalesced coefficient staging. "B2B" = GPU dispatches issued back to back (steady state inside an encoder pipeline); "interleaved" timings in §6.3 were inflated by the GPU clocking down between CPU runs. All outputs bit-exact vs SVT NEON.

| Bit depth | Tx mix | NEON 1T (ms) | NEON 10T (ms) | Metal B2B kernel / wall (ms) | B2B wall vs NEON 10T |
|---|---|---:|---:|---:|---:|
| 8 | all 4x4 | 1.986 | 0.500 | 0.418 / 0.758 | 0.66x |
| 8 | all 8x8 | 0.859 | 0.282 | 0.265 / 0.501 | 0.56x |
| 8 | all 16x16 | 0.727 | 0.254 | 0.248 / 0.470 | 0.54x |
| 8 | all 32x32 | 0.778 | 0.261 | 0.294 / 0.518 | 0.50x |
| 8 | all 64x64 | 0.608 | 0.215 | 0.479 / 0.740 | 0.29x |
| 8 | mixed | 0.930 | 0.464 | 0.321 / 0.552 | 0.84x |
| 10 | mixed | 1.233 | 0.788 | 0.341 / 0.589 | 1.34x |

Dispatch floor (1 block): ~0.02 ms GPU, ~0.22 ms wall (commit + wait). Throughput: 4x4 ≈ 9.4 Gpix/s, 16x16 ≈ 9.8 Gpix/s, 64x64 ≈ 3.9 Gpix/s (4 Mpix batches, back to back).

### 6.5 macOS input-path bottleneck: SvtAv1EncApp mmap reader (single process, 3 runs, CPU-only, CRF 36)

`sample` profiling showed SvtAv1EncApp's main thread at 100% in `_platform_memmove` / `__mmap`: on macOS the app
mmaps each plane of every frame and copies from the fresh mapping inside `svt_av1_enc_send_picture`, so
first-touch page faults serialize the pipeline. `--allow-mmap-file 0` (buffered `fread`) produces
**byte-identical bitstreams** (md5 equal at every point below). MetalAV1's build now defaults to buffered input
on Apple (`#if METALAV1_ENABLE && __APPLE__` in `app_config.c`; `--allow-mmap-file 1` restores mmap).

| Clip | Preset | mmap (upstream default) fps | buffered fps | Gain |
|---|---|---:|---:|---:|
| pedestrian 375f | P4 | 53.6 | 60.8 | 1.13x |
| pedestrian 375f | P8 | 111.0 | 178.7 | 1.61x |
| pedestrian 375f | P10 | 114 (47–158, unstable) | 418.5 | 2.6–3.7x |
| pedestrian 375f | P12 | 179.3 | 442.5 | 2.47x |
| park_joy 250f | P10 | 182.9 | 200.5 | 1.10x |
| park_joy 250f | P12 | 196 (excl. 136 outlier) | 240.2 | 1.22x |

This is a CLI/IO fix, not a GPU gain: it applies equally to upstream SVT-AV1 whenever `--allow-mmap-file 0` is
passed, so every comparison from §6.6 on uses buffered input on **both** arms.

### 6.6 Frontier v2: buffered input on every arm (`scripts/run_frontier_sweep_v2.sh`)

Harness change: timed encodes run strictly one at a time; dav1d verification + PSNR/SSIM/XPSNR then run on 9
parallel jobs (no timing). Whole two-clip sweep: ~15 min (was > 1 h). All 96 bitstreams dav1d PASS.

**pedestrian ×3 loop (1125 frames, 1 timing run per CRF)**

| Config | fps | vs P4 | Cores | BD PSNR-Y | Pareto |
|---|---:|---:|---:|---:|---|
| SVT P4 | 61.18 | 1.00x | 8.4 | 0.00% | yes |
| **MetalAV1 P4** | **68.06** | **1.11x** | 7.7 | **+1.69%** | **yes** |
| SVT P6 | 98.27 | 1.61x | 8.2 | +13.87% | yes |
| MetalAV1 P6 | 102.94 | 1.68x | 7.5 | +15.69% | yes |
| MetalAV1 P8 | 186.90 | 3.05x | 6.5 | +45.48% | |
| SVT P8 | 202.35 | 3.31x | 7.8 | +44.46% | yes |
| Chunked P10 (2×lp5) | 351.04 | 5.74x | 7.6 | +114.21% | |
| MetalAV1 P10 (brain off) | 380.05 | 6.21x | 6.5 | +114.03% | |
| SVT P10 | 396.60 | 6.48x | 7.8 | +113.61% | yes |
| MetalAV1 P12 (brain off) | 403.24 | 6.59x | 6.4 | +148.26% | |
| **SVT P12** | **427.18** | **6.98x** | 7.8 | +147.95% | yes |

**park_joy (250 frames, 2 timing runs per CRF)**

| Config | fps | vs P4 | Cores | BD PSNR-Y | Pareto |
|---|---:|---:|---:|---:|---|
| SVT P4 | 40.37 | 1.00x | 7.9 | 0.00% | yes |
| **MetalAV1 P4** | **46.17** | **1.14x** | 7.2 | **+1.26%** | **yes** |
| SVT P6 | 71.28 | 1.77x | 7.5 | +10.37% | yes |
| MetalAV1 P6 | 74.26 | 1.84x | 7.0 | +11.27% | yes |
| SVT P8 | 110.17 | 2.73x | 7.6 | +15.34% | yes |
| MetalAV1 P8 | 111.87 | 2.77x | 6.8 | +15.96% | yes |
| SVT P10 | 210.94 | 5.23x | 7.5 | +33.08% | yes |
| SVT P12 | 225.46 | 5.59x | 7.3 | +39.46% | yes |

Takeaways: with the IO stall gone, single-process CPU SVT reaches **427 fps (pedestrian) / 225 fps (park_joy) at
1080p P12**; chunking no longer helps (cores already ~7.8/10 busy). The current Metal offload is a Pareto point at
P4 (+11–14% fps, +1.3–1.7% BD) and roughly neutral at P6/P8; at P10/P12 it is 4–5% *slower* because the GPU ME
stage (~1.65–1.8 ms/frame GPU, ~1.45–1.6 ms/frame CPU wait) sits on the critical path.

### 6.7 Stage 1 (CPU tuning) and Stage 2 (GPU ME off the critical path) — 2026-12-05

Interleaved A/B (`scripts/ab_encoders.py`, 600 frames of the ×3-loop clips, 3 runs, CRF 36). Note: a background
browser was using ~1.5 cores during these runs, so run-to-run noise is ±5–10%; differences below that are not resolved.

**Stage 1 — PGO retrained on P2–P12 (was P2–P6):** −2% to +1% across P4/P8/P10/P12 on both clips (byte-identical
output). No gain. **Parallelism level / QoS:** `--lp 5`, `--lp 6`, per-stage QoS on/off at P8–P12: every variant within
noise (−7% to +10%, inconsistent across clips). SVT's defaults (lp 4 on 10 cores) are already right for the M4.

**Stage 2 — mini-GOP GPU pre-submission** (`pd_process.c` queues GPU ME for the whole mini-GOP before releasing pictures
to ME threads; in-flight limit 24 → 64; brain hooks default OFF at enc_mode ≥ 10, fixed at encoder init):
- Bit-exact with the previous late-submit GPU path at P10/P12 and deterministic across reruns (md5 equal).
- P4 output changed: the old 24-slot limit silently forced timing-dependent CPU fallbacks with 32-frame mini-GOPs (old
  P4 GPU output was not reproducible); now `fallbacks=0` and reruns are identical.
- CPU wait for GPU results: ~1.5 → ~1.1 ms/frame at P10/P12.

Frontier verification (`scripts/run_frontier_stage2.sh`, PGO build, buffered input, all 64 bitstreams dav1d PASS):

| Clip | Preset | CPU SVT fps | MetalAV1 fps | GPU/CPU | BD PSNR-Y delta | CPU cores (CPU / GPU arm) |
|---|---|---:|---:|---:|---:|---|
| pedestrian ×3 | P4 | 65.34 | 65.45 | 1.00x | +1.95% | 8.5 / 7.5 |
| pedestrian ×3 | P8 | 216.26 | 215.78 | 1.00x | +1.0% | 8.0 / 7.0 |
| pedestrian ×3 | P10 | 433.80 | 425.10 | 0.98x | +0.4% | 8.2 / 6.9 |
| pedestrian ×3 | P12 | 465.94 | 451.28 | 0.97x | +0.3% | 8.3 / 6.8 |
| park_joy | P4 | 41.36 | 48.32 | **1.17x** | +1.53% | 8.0 / 7.0 |
| park_joy | P8 | 112.03 | 113.47 | 1.01x | +0.6% | 7.7 / 6.9 |
| park_joy | P10 | 217.70 | 209.81 | 0.96x | +0.0% | 7.7 / 6.5 |
| park_joy | P12 | 234.07 | 225.90 | 0.97x | +0.03% | 7.4 / 6.2 |

Diagnosis: with GPU ME the encoder uses 1.2–1.5 fewer CPU cores, but fps does not rise — the pipeline is latency-starved,
not CPU-bound. GPU ME at P12 costs ~1.65–1.74 ms/frame (measured by stage skipping: ~0.31 ms submission floor, ~0.48 ms
HME L0, ~0.31 ms HME L1, ~0.64 ms 85-partition SB64 search), and SVT keeps a bounded number of pictures in flight.
Profiled with GPU on: svt-me 2.6 → 1.0 cores, svt-md 4.3 → 5.7 cores (MD absorbs the freed cores and is now the limit).

### 6.8 Upper bound for "GPU decides, CPU encodes" mode decision (2026-12-05)

Diagnostic-only switch `METALAV1_MD_ORACLE` (guarded in `enc_dec_process.c`, never set in production) makes SVT's mode
decision as cheap as a perfect external decision could make it: bit0 strips optional MD search (NSQ, tx-type search, PME,
compound, CfL / filter-intra / inter-intra, warp / OBMC); bit1 forces a fixed 64x64 partition (PD0 skipped); bit2 forbids
blocks below 32x32. CPU path, 600 frames, 2 runs, CRF 36 (quality ignored: this is a speed ceiling only).

| Clip | Preset | normal | tools off | ≥32x32 | both | fixed 64x64 | 64x64 + tools off |
|---|---|---:|---:|---:|---:|---:|---:|
| pedestrian ×3 | P8 | 192.0 | 1.09x | 1.08x | 1.15x | 1.28x | 1.27x |
| pedestrian ×3 | P12 | 432.1 | 1.02x | 0.96x | 0.99x | 1.09x | **1.10x** |
| park_joy ×3 | P8 | 109.2 | 1.10x | 1.11x | 1.19x | 1.54x | 1.54x |
| park_joy ×3 | P12 | 243.4 | 0.99x | 1.02x | 1.01x | 1.30x | **1.32x** |

Profile at P12 with the cheapest possible decision (fixed 64x64 + tools off): svt-md still ~3.8 cores — inter prediction
(jnt/2d convolve), 64x64 forward transforms, quantize/inv-quantize, variance, distortion — i.e. the cost of predicting and
encoding the chosen blocks, not of searching. svt-me 2.3–2.9 cores, svt-ec 0.55–1.36 cores.

Conclusion: moving only the *decision* to the GPU caps at ~1.1–1.3x at P12 (before GPU ME). Reaching 900 fps requires
the GPU to also *execute* the decision — prediction, forward transform, quantization, reconstruction — leaving the CPU
with entropy coding, rate control and loop-filter application (GPU-resident encode pass, ROADMAP 6.6).

### 6.9 GPU ME true throughput vs reported time (`metalav1_bench_svt_me`, 2026-12-05)

New standalone benchmark drives the production GPU ME pipeline through its C bridge on synthetic 1080p frames with the
request shapes SVT issues at P12 (traced via `METALAV1_ME_TRACE`), pre-submitting 16-frame mini-GOPs like `pd_process.c`.

| Mode | Reported avg GPU time per CB | Actual throughput |
|---|---:|---:|
| back to back | 1.66 ms | **0.87 ms/frame (~1,150 fps capacity)** |
| 2 ms idle gap between frames | 1.64 ms | 2.80 ms/frame (gap-dominated) |

Per-stage (by skipping): 85-partition SB64 ~0.51 ms, HME L0 ~0.16 ms, HME L1 ~0.11 ms per frame of throughput. The
per-CB GPUStart/End time overstates cost because queued command buffers overlap. Separately (`idle.mm` probe), the same
1M-thread job takes 0.04 ms back to back but 0.125–0.185 ms after 1–5 ms of GPU idle (clock ramp-down).

Conclusion: GPU ME throughput is not what limits MetalAV1 at P12 (~450 fps); kernel optimisation is deferred until the
GPU-resident pipeline needs the budget. GOP depth probe at P12 (`--hierarchical-levels 5` vs default): +4–7% on both CPU
and GPU arms — the reference dependency chain contributes but is not a hard wall.

### 6.10 Stage 3a: GPU intra partition decision injected into SVT (all-intra, P8, 60 frames, 2026-12-05)

`METALAV1_GPU_INTRA_PART=1`: `gpu_intra_part.metal` scores 5 intra modes (DC/V/H/SMOOTH/PAETH, source neighbours,
AV1 availability rules) for all 85 square blocks per SB with 8x8 Hadamard SATD; `enc_dec_process.c` picks the
partition bottom-up (J = SATD + lambda * bits, lambda = k * dc_q(qindex)), clamps it to PD1's allowed square-size
range and writes it into PD0's partition tree (pred-part-only, no NSQ). All bitstreams dav1d PASS, recon == dav1d.

| k (`METALAV1_GPU_PART_LAMBDA`) | pedestrian: speed / BD PSNR-Y | park_joy: speed / BD PSNR-Y |
|---|---|---|
| SVT PD0 (anchor) | 1.00x / 0% | 1.00x / 0% |
| 0 | 0.52x / +24.4% | 0.64x / +6.5% |
| 0.06 | 0.72x / +10.5% | 0.81x / +5.0% |
| 0.12 | 0.83x / +7.8% | 0.92x / +6.2% |
| 0.25 | 0.93x / +7.6% | 1.07x / +16.3% |
| 0.5 | 0.95x / +11.4% | 1.21x / +40.1% |
| 1 / 2 / 4 | ~1.0x / +17–21% | ~1.3x / +68–102% |

Findings: (1) the injection path is correct — needed two fixes found by dav1d: the GPU tree must stay inside PD1's
per-SB allowed square-size range (else regions get no tested block), and slots holding GPU buffers must be released
before the memory manager at shutdown; (2) this first open-loop decision model is 5–8% worse than SVT PD0 at its best
lambda and not faster (PD0 still runs; extra splits add PD1 work). Decision quality is the gating problem for Stage 3.

---

## Phase 7 — Best Speed at Equal Quality

### 7.1 Equal-quality baseline (`scripts/run_frontier_p7.sh`, 2026-12-05)

Equal-quality speedup = MetalAV1 fps / SVT fps interpolated (log-fps, piecewise linear in BD PSNR-Y) along SVT P2–P8 at
the same BD-rate. Same binary both arms, buffered input, 4 CRFs, all bitstreams dav1d PASS.

| MetalAV1 (GPU ME) | park_joy fps / BD / equal-quality speedup | pedestrian fps / BD / equal-quality speedup |
|---|---|---|
| P3 | 21.07 / −4.19% / 0.844x | 27.22 / −11.62% / 0.993x |
| P4 | 46.14 / +1.53% / 0.920x | 68.78 / +1.90% / 1.039x |
| P5 | 55.80 / +2.90% / 1.026x | 85.17 / +9.56% / 0.988x |
| P6 | 68.74 / +11.53% / 0.932x | 104.03 / +14.85% / 1.038x |
| P7 | 86.55 / +14.51% / 0.942x | 137.00 / +31.48% / 1.000x |

Conclusion: today's GPU path is ~1.0x at equal quality (±5%): its fps gain is matched by its BD-rate cost.

P4 CPU profile (share of busy CPU): mode decision ~58–63%, **motion estimation ~26–27%** (HME `svt_sad_loop_kernel`
~1.9 cores), TPL + loop restoration + CDEF ~8–10%.

### 7.2 GPU ME vs SVT CPU ME divergence (`METALAV1_ME_VERIFY=1`, P4, 64 frames)

Verify mode runs CPU ME after the GPU result on every SB, keeps the CPU result, and counts differences.

| Differs | pedestrian | park_joy |
|---|---:|---:|
| HME search centre (per ref) | 43.4% | 53.9% |
| do_ref (ref pruning) | 3.2% | 2.9% |
| MV 64x64 / 32x32 / 16x16 / 8x8 | 27% / 41% / 45% / 50% | 23% / 26% / 29% / 32% |

The GPU ME is a different search, not a port of SVT's, which explains its +1.5–2% BD-rate cost. Making it bit-exact
removes that cost; with ME at ~26% of P4 CPU, an exact offload has a ~1.37x equal-quality ceiling at P4.

### 7.3 Exact GPU HME (pre-HME + HME L0): bit-identical encodes, P4 1.04–1.11x

Apple M4 (4P+6E, 10-core GPU, 16 GB), macOS 27.2.1, Apple clang 21.0.0, `build/metalav1` Release (no PGO), buffered
input on both arms. `scripts/ab_encoders.py`, interleaved runs, CRF 30 (P4: full clips, 3 runs; others 200 frames,
2 runs). Both arms are the same binary: `METALAV1_GPU=0` vs exact GPU HME (`METALAV1_ME_EXACT=1` for P6+).

| Clip | Preset | CPU-only fps | Exact GPU HME fps | Speedup | Bitstream |
|---|---|---:|---:|---:|---|
| pedestrian (375 f) | P4 | 52.6 | 54.7 | **1.04x** | identical (md5 447b5bfc) |
| park_joy (250 f) | P4 | 38.5 | 42.7 | **1.11x** | identical (md5 9a01c024) |
| park_joy | P2 | 8.7 | 9.1 | 1.05x | identical |
| park_joy | P6 | 70.6 | 69.9 | 0.99x | identical |
| park_joy | P8 | 98.6 | 97.7 | 0.99x | identical |
| park_joy | P10 | 190.6 | 172.7 | 0.91x | identical |

Equal-quality speedup = fps speedup (BD-rate change is exactly 0). Default: on at P≤5. Per-frame GPU work at P4
(pedestrian): 0.83 G absolute differences in ~10k window searches, 4.1 ms GPU time sustained (~200 G/s); the user CPU
time of a P4 encode drops ~5.5%. Run-to-run noise on this machine is ±5%, hence interleaved medians.

### 7.4 Exact GPU CDEF strength search: bit-identical, but slower end to end (opt-in only)

Same machine and toolchain as §7.3. `scripts/ab_encoders.py`, 300 frames, 5 interleaved runs, CRF 30, `loop3_*`
clips. Both arms have exact GPU HME at its default; the only difference is `METALAV1_CDEF_EXACT`.

| Clip | Preset | CDEF search on CPU | CDEF search on GPU | Ratio | Bitstream |
|---|---|---:|---:|---:|---|
| pedestrian | P4 | 61.5 | 59.6 | 0.97x | identical (md5 52bd494b) |
| park_joy | P4 | 43.7 | 42.2 | 0.97x | identical (md5 44a39b24) |
| park_joy | P6 | 65.5 | 62.1 | 0.95x | identical (md5 8303504b) |

Where the time goes (P4 `sample` profile, 15 s, exact HME on): mode decision 75.6% of busy CPU, open-loop ME 10.0%,
entropy coding 4.7%, CDEF 3.7% (search ~3.2%), loop restoration 2.6% (search ~2.4%), TPL 2.0%. The GPU kernel
(`metalav1_cdef_exact` bench, 1080p, every unit active, P4's six strengths) takes 2.5 ms/frame back to back; inside
the encoder a frame's search takes 2.0–4.9 ms of GPU time (shared with the HME batches, and the GPU clocks down
between bursts), and CDEF threads waited 3–5 ms per frame. Without waiting (`METALAV1_CDEF_WAIT=0`, CPU search when
the GPU is behind) the GPU result was never ready in time: 0 of 13,303 filter blocks.

### 7.5 Other Apple Silicon chips (issue #3)

All results above are from one base M4. Chips differ in exactly the things this design depends on: GPU core count
and clock (how fast a picture's batches return), P/E core mix (how fast SVT's ME threads reach each block), and
memory bandwidth. `scripts/bench_chip.sh` measures one machine end to end and prints a block for this table: it
records the hardware and toolchain, runs `ctest`, then interleaves CPU-only SVT-AV1 with the exact GPU paths on
the same binary (`scripts/ab_encoders.py`; exact variants must match CPU-only's md5, so the fps ratio *is* the
equal-quality speedup), and collects the per-stage hit/readiness counters. `FRONTIER=1` adds the full P2–P8
frontier (`scripts/run_frontier_p7.sh`, ~1–2 h).

```bash
# clips: build/test_clips/real_park_joy_1080p.y4m, real_pedestrian_1080p.y4m (Xiph, see README)
scripts/bench_chip.sh                      # P4 and P6, whole clips, 3 runs, CRF 30
PRESETS="2 4 6 8" FRAMES=200 scripts/bench_chip.sh
```

| Chip | CPU (P+E) | GPU cores | Memory | macOS / clang | P4 exact HME L0 | + L1 | + L1 async | P6 + L1 async | Source |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| M4 | 4+6 | 10 | 16 GB | 27.2.1 / 21.0.0 | 1.04–1.11x | pending | pending | pending | §7.3 |
| M1 / M1 Pro / M1 Max | | | | | | | | | wanted |
| M2 / M2 Pro / M2 Max | | | | | | | | | wanted |
| M3 / M3 Pro / M3 Max | | | | | | | | | wanted |
| M4 Pro / M4 Max | | | | | | | | | wanted |

Speedups are fps vs CPU-only SVT-AV1 on the same machine (pedestrian–park_joy range); every exact row must be
"identical" in the report's Bitstreams column. What to look for: on chips with more GPU cores the `gpu not ready`
counters should fall and the level-1 / async columns gain; on M1 (no `i8mm`, older GPU) the CPU baseline is slower,
which favours the offload. Please attach the whole `build/bench_chip/<timestamp>/` directory to issue #3.

---

## Phase 8 — Where a P4 encode's time goes on an M4: P/E cores and the reference chain (2026-12-07)

Apple M4 (4P+6E, 10-core GPU, 16 GB), macOS 27.2.1, Apple clang 21.0.0, `build/metalav1` Release + ThinLTO (no PGO),
buffered input, branch `gpu-exact-me-l1-and-offloads` (e35beec + working tree). Clip unless noted: `park_joy` 1080p,
250 frames, P4, CRF 30. The desktop was in normal use (run-to-run wall noise ±3–5%), so CPU work is compared by
retired cycles, which repeat to ~1%.

Tools added for this section:
- `tools/pe_time.c` — runs a command and reports wall time, P-core and E-core CPU time, instructions and cycles
  (`proc_pid_rusage`, `RUSAGE_INFO_V6`).
- `METALAV1_PIPE_TRACE=1` + `scripts/pipe_trace.py` — one line per picture-level pipeline event (picture manager
  start, mode decision begin/end and every mode decision task with the CPU it ended on, DLF/CDEF/restoration end,
  entropy coding begin/end, packetization). Off by default; bitstream unchanged with it on.

### 8.1 P-core / E-core accounting

| Config | Wall (s) | CPU (s) | P-core time (s) / cores busy | E-core time (s) / cores busy | Instructions | Cycles |
|---|---:|---:|---:|---:|---:|---:|
| CPU-only (`METALAV1_GPU=0`) | 6.06–6.27 | 47.4–48.5 | 21.4–21.6 / 3.45–3.54 of 4 | 26.0–27.0 / 4.2–4.3 of 6 | 590 G | 157–160 G |
| + exact GPU HME (L0) | 5.81–5.82 | 43.4 | 20.0–20.2 / 3.44–3.47 | 23.3–23.4 / 4.0 | 502–503 G | 144 G |

- Per core type (`pe_time`, CPU-only run): P cores 384 G instructions in 84.5 G cycles (3.9 GHz average, IPC 4.55),
  E cores 208 G instructions in 70.9 G cycles (2.8 GHz, IPC 2.94). 54% of the CPU time is spent on E cores, but
  they retire 35% of the instructions: one E core does 0.46x the work of a P core on this code.
- The P cores are ~87% busy, the E cores ~72%.
- Exact GPU HME removes 15% of the instructions and 8.5% of the cycles, almost all of it E-core time (−2.7 s E,
  −1.3 s P), and wall time improves 4%: taking work off the E cores is worth about half as much as its CPU share.
- `--lp 5` / `--lp 6` (16 / 20 pictures and mode decision threads in flight instead of 12): 6.28–6.52 s vs
  6.23–6.35 s, identical bitstream. More pictures in flight do not help at P4 either (BENCHMARKS §6.7 measured
  P8–P12).

### 8.2 The reference chain (`METALAV1_PIPE_TRACE`)

Medians per temporal layer, CPU-only, ms. `md` = wall time of mode decision, `md thr` = thread time in mode
decision tasks, `par` = their ratio, `P` = share of that thread time on P cores, `total` = picture manager start →
packetization.

| Layer | Pictures | md | md thr | par | P | DLF | CDEF | rest | EC | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 9 | 102.6 | 468.8 | 4.6 | 0.75 | 9.3 | 4.2 | 2.5 | 16.4 | 137.3 |
| 1 | 10 | 42.2 | 184.6 | 4.4 | 0.71 | 0.0 | 3.4 | 2.1 | 12.9 | 73.6 |
| 2 | 18 | 45.0 | 175.6 | 3.9 | 0.74 | 0.0 | 3.3 | 2.5 | 10.6 | 69.4 |
| 3 | 36 | 37.2 | 165.0 | 4.4 | 0.72 | 0.0 | 2.9 | 2.3 | 9.7 | 55.8 |
| 4 | 64 | 38.0 | 138.9 | 3.7 | 0.66 | 0.0 | 2.9 | 2.5 | 7.1 | 53.2 |
| 5 (not referenced) | 112 | 32.5 | 86.3 | 2.7 | 0.58 | 0.0 | 0.1 | 0.0 | 4.1 | 39.1 |

- Time-weighted, only **2.6 pictures are in flight and 2.0 in mode decision** (12 slots available); for 15% of the
  time no picture is in mode decision at all, for 23% exactly one.
- Reason: the reference pictures of a mini-GOP form a nearly serial chain. A picture is started when all its
  references are reconstructed **and** entropy coded (it inherits the entropy contexts of its primary reference,
  `frame_end_cdf_update_mode`), and in the trace every layer-3 and layer-4 picture starts at the moment the previous
  picture of its own layer is packetized. Timeline of one mini-GOP: layer-4 picture 98 is packetized at 2276.4 ms →
  pictures 97, 99 (layer 5) and 102 (layer 4) start at 2276.4 ms; 102 is packetized at 2353.8 ms → 101, 103, 106
  start at 2353.9 ms; and so on. 16 of the 32 pictures of a mini-GOP are on that chain.
- A chain picture's latency is mode decision (~70%), entropy coding (13–17%, one thread, runs after the loop
  filters) and the loop filters (~10%).
- Mode decision of one picture keeps only ~4 threads busy, although the superblock wavefront of a 1080p picture
  (30×17 superblocks, top-right dependency) allows ~8 with equal superblock costs: with rows on both core types the
  wavefront advances at the pace of its slowest row.

### 8.3 Scheduling experiments (all bit-identical to the baseline; none kept)

Wall time, same clip and settings, 2–3 interleaved runs each; baseline 6.03–6.43 s across these sessions.

| Experiment | Wall (s) | Baseline in the same session (s) | Note |
|---|---:|---:|---|
| Per-stage QoS off (`METALAV1_QOS=0`) | 6.41 | 6.27 | noise |
| Per-task QoS: user-interactive while a thread works on a reference picture (MD, filters, EC), utility / default / user-initiated otherwise | 6.03–6.08 | 6.18–6.43 | ≤ 2%, inside the noise; P share of layer-5 MD 0.58 → 0.45, reference pictures 0.72 → 0.69–0.78 |
| Same, background QoS for non-reference work | 6.70–7.64 | 6.10–6.52 | slower: P cores only 2.7 busy, background threads are throttled |
| Per-task QoS + at most 4 / 5 / 6 wavefront rows of a reference picture in work | 6.15–6.31 / 6.08–6.17 / 5.97–6.20 | 6.08–6.18 | P share of reference-picture MD 0.72 → 0.85–0.88, MD wall time unchanged (38–40 ms at layer 3/4) |

`pthread_cpu_number_np()` shows that macOS 27 runs threads of every QoS class, background included, on P cores when
they are free; the class only decides who keeps a P core under contention, and that shifts the shares by ~10 points,
not enough to change a picture's latency. With 4 rows on P cores a layer-3 picture still needs 35–40 ms: its mode
decision is ~125 ms of P-core work, i.e. ≥ 31 ms on four P cores. The reference chain is bound by P-core work, not
by thread placement.

### 8.4 Upper bounds for restructuring the chain (diagnostic builds, not bit-exact, removed again)

| Oracle | park_joy P4 wall (s) | pedestrian P4 wall (s, 375 f) | Reading |
|---|---:|---:|---|
| Baseline, CPU-only | 6.20–6.39 | 5.97–6.22 | |
| Dependent pictures start when the reference's reconstruction is ready, without waiting for its entropy coding (stale contexts, undecodable stream) | 5.87–5.99 (**+5.5%**) | 5.86–6.07 (+2%) | ceiling for taking entropy coding off the chain |
| Exact GPU HME | 5.85–5.92 | 5.90–5.93 | |
| Exact GPU HME + the same oracle | 5.48–5.71 (+5% over HME) | 5.87 (+1%) | |
| `frame_end_cdf_update_mode = 0` (no context inheritance at all) | 6.43–6.48 (slower) | — | 16% more CPU work, mode decision per picture slower once more pictures overlap |

Taking entropy coding off the chain exactly is possible (the frame-end contexts depend only on mode decision
output, except the three loop-restoration CDFs; CDEF strengths are coded as literals), but it needs a second,
context-only entropy pass per reference picture, and the ceiling above is before that cost. Not implemented.

### 8.5 RDOQ with precomputed contexts on Arm (`svt_av1_get_nz_map_contexts_2d_rows_neon`) — kept, default on

SVT-AV1 v4.3.1 compiles six code paths only for x86 (`SVT_X86_ONLY_KERNEL_PATHS`) because the kernels they are
built around have no Arm SIMD version. The largest is in RDOQ (`svt_av1_optimize_b`, inlined into
`svt_aom_quantize_inv_quantize`: 13–14% of busy CPU at P4, the hottest function of the encoder): on x86 the
`TX_CLASS_2D` coefficient contexts are computed once per block by an AVX2 kernel and then read from a table,
refreshed where a level changes; on Arm every coefficient recomputes its context from five neighbouring levels.
MetalAV1 added the NEON kernel (built from the helpers of the existing `svt_av1_get_nz_map_contexts_neon`) and
enabled the path on Arm; `METALAV1_RDOQ_NZ_CTX=0` selects the old path. Upstream main now carries the same NEON
kernel (a54f54f3), so the patch keeps only the `METALAV1_RDOQ_NZ_CTX` runtime override.

Correctness: `metalav1_rdoq_ctx_exact` (CTest): 4,024,000 contexts over all 19 transform sizes, every row count,
level patterns from all-zero to saturated, NEON vs SVT's C kernel, 0 mismatches. Encodes with the path on and off
are byte-identical for 40 of 40 pairs (pedestrian, park_joy, synthetic 10-bit, motion; P2/P4/P6/P8/P10; CRF 20 and
40) and in every run below.

CPU work, park_joy P4 250 f (`tools/pe_time`): 592.9 G → 584.4 G instructions (−1.4%), 160.4 G → 158.5 G cycles
(−1.2%) in back-to-back runs; −2% to −3% cycles in a later, noisier session.

End to end, `scripts/ab_encoders.py`, 5 interleaved runs (P2: 3 runs, 96 frames), 250 frames, CRF 30, same binary;
`cpu` = `METALAV1_GPU=0 METALAV1_RDOQ_NZ_CTX=0`, `hme` = exact GPU HME (`METALAV1_ME_EXACT=1 METALAV1_HME_L1=0`):

| Clip | Preset | cpu fps | cpu + RDOQ path | hme | hme + RDOQ path | Bitstream |
|---|---|---:|---:|---:|---:|---|
| park_joy | P2 | 8.8 | 8.9 (1.007x) | — | — | identical (md5 0936a526) |
| park_joy | P4 | 41.8 | 42.7 (1.023x) | 44.3 (1.060x) | **44.5 (1.064x)** | identical (md5 c91a8dfe) |
| park_joy | P6 | 74.6 | 75.9 (1.018x) | 75.6 (1.013x) | **77.0 (1.033x)** | identical (md5 5619ef04) |
| pedestrian | P4 | 64.2 | 64.8 (1.009x) | 66.2 (1.032x) | **66.4 (1.035x)** | identical (md5 4c7dee86) |
| pedestrian | P6 | 101.6 | 103.0 (1.014x) | 103.1 (1.015x) | **103.7 (1.021x)** | identical (md5 0f2744c4) |

The RDOQ path is worth 1–2% on its own. The `hme` columns also re-measure exact GPU HME with the lock-free result
lookup (`svt_exact_hme_core.cpp`): 1.03–1.06x at P4 and now positive at P6 (was 0.99x in §7.3; a run of
`scripts/bench_chip.sh` earlier the same day, before that change and under heavier background load, had it at
0.85–0.97x).

Tried on top and not kept: writing the level-0/1 branch of `update_coeff_simple()` so that Apple Clang emits one
straight-line sequence for zero and one coefficients (it otherwise branches on the coefficient being zero, and after
that on |level| ≤ 1): cycles within run-to-run noise of the unmodified code (157.2–159.5 G vs 158.4–158.6 G).

### 8.6 Stack of the exact paths with ThinLTO + PGO (`scripts/build_pgo.sh`, profile retrained on this tree)

P4, 250 frames, CRF 30, 5 interleaved runs; baseline `cpu` = `build/metalav1` (no PGO), `METALAV1_GPU=0`,
`METALAV1_RDOQ_NZ_CTX=0`. All ten variants' bitstreams are identical per clip (md5 c91a8dfe / 4c7dee86).

| Clip | cpu | PGO cpu | PGO + RDOQ path | PGO + RDOQ path + exact GPU HME | no PGO: RDOQ path + exact GPU HME |
|---|---:|---:|---:|---:|---:|
| park_joy | 42.7 | 43.0 (1.006x) | 44.3 (1.037x) | **45.5 (1.064x)** | 43.9 (1.027x) |
| pedestrian | 62.9 | 63.5 (1.011x) | 63.8 (1.015x) | **66.2 (1.054x)** | 65.3 (1.039x) |

Everything bit-exact that exists today adds up to **1.05–1.06x at P4** on this machine. Individual runs vary by ±3%
(e.g. the no-PGO HME + RDOQ column is 1.064x / 1.035x in §8.5 and 1.027x / 1.039x here), so differences of 1–2%
between columns are at the resolution limit of five runs.

---

## Phase 9 — Fast presets: entropy coding off the reference chain, Metal ME back on (2026-12-08)

Apple M4 (4P+6E, 10-core GPU, 16 GB), macOS 27.2.1, Apple clang 21.0.0, `build/metalav1` Release + ThinLTO (no PGO),
buffered input, branch `gpu-exact-me-l1-and-offloads` (3b638d2 + working tree). On battery for this session
(Low Power Mode off). Clips re-downloaded from media.xiph.org; `park_joy` (first 250 frames) and `pedestrian_area`
reproduce the P4 bitstreams of §8 byte for byte (md5 c91a8dfe / 4c7dee86). `×3` = the clip three times in a row
(750 / 1125 frames), so that process start-up does not dominate at 300–500 fps. New held-out clips, not used for
any decision before this section's defaults were chosen from the first two: `crowd_run_1080p50` and
`rush_hour_1080p25` (500 frames each).

### 9.1 At fast presets entropy coding is the reference chain

`METALAV1_PIPE_TRACE`, CPU-only, CRF 36, 600 frames; medians per temporal layer in ms (as §8.2):

| Clip, preset | Layer | md | EC | total | | Pictures in mode decision (time-weighted) | No picture in mode decision |
|---|---|---:|---:|---:|---|---:|---:|
| park_joy ×3, P12 (251 fps) | 0 | 11.0 | 15.2 | 27.9 | | 2.2 | 35% of the time |
| | 1 | 4.9 | 11.8 | 19.0 | | | |
| | 2 | 5.8 | 8.1 | 16.0 | | | |
| | 3 | 7.9 | 6.1 | 16.9 | | | |
| | 4 (not referenced) | 8.4 | 2.5 | 13.0 | | | |
| pedestrian ×3, P12 (465 fps) | 0 | 7.9 | 2.8 | 14.2 | | 3.1 | 15% |
| | 1 | 5.4 | 1.5 | 8.3 | | | |

On high-bitrate content a reference picture's single-threaded entropy coding takes longer than its mode decision,
and every dependent picture waits for it, because it starts from the reference's final CDFs
(`frame_end_cdf_update_mode`, §8.2). Busy CPU by stage at park_joy P12 (`sample`): mode decision 4.1 cores, ME 1.7,
entropy coding 1.5, everything else 0.5.

### 9.2 Entropy-context inheritance off (`METALAV1_CDF_INHERIT=0`), and the Metal ME lane on top

With inheritance off every frame starts from the default CDFs (`primary_ref_frame = NONE`), so a picture only waits
for its references' reconstruction. This changes the bitstream, so it is scored on the frontier
(`scripts/run_frontier_p9.sh`, `scripts/frontier.py`): 4 CRFs (24/30/36/42), one timed encode per CRF run alone,
fps = frames / wall clock from process start, BD-rate vs SVT P8, **equal-quality speedup** = fps / SVT's fps
interpolated along its own P5–P13 curve (CPU-only, inheritance on, i.e. upstream behaviour) at the same BD PSNR-Y.
Every one of the 288 bitstreams behind the table decodes with standalone `dav1d` to the exact frame count.

`a` = inheritance off, CPU-only. `b` = inheritance off + Metal ME lane (`METALAV1_ME_EXACT=0`, brain off).
`c` = inheritance off + exact GPU HME. Cells: fps / BD PSNR-Y / equal-quality speedup (— where the point lies
outside SVT's curve; then compare fps at the BD-rate shown).

| Preset | Config | park_joy ×3 | pedestrian ×3 | crowd_run (held out) | rush_hour (held out) |
|---|---|---|---|---|---|
| P5 | SVT | 54.2 / −11.75% | 83.0 / −24.87% | | |
| | a | 57.8 / −12.11% / — | 80.4 / −25.37% / — | | |
| | c | 59.6 / −12.11% / — | 80.1 / −25.37% / — | | |
| P6 | SVT | 73.3 / −4.06% | 102.0 / −21.27% | 72.0 / −6.94% | 97.7 / −19.07% |
| | a | 82.1 / −4.43% / 1.136x | 102.5 / −21.46% / 1.016x | 75.6 / −6.94% / — | 95.7 / −18.35% / 0.953x |
| | b | 87.0 / −4.26% / 1.196x | 106.7 / −21.13% / 1.042x | 79.1 / −7.45% / — | 98.0 / −18.05% / 0.965x |
| | c | 84.8 / −4.43% / 1.174x | 102.4 / −21.46% / 1.015x | | |
| P7 | SVT | 89.5 / −1.04% | 137.3 / −9.17% | 86.3 / −2.67% | 139.7 / −9.52% |
| | a | 100.0 / −1.34% / 1.140x | 142.7 / −8.38% / 1.002x | | |
| | c | 102.2 / −1.34% / 1.165x | 144.3 / −8.38% / 1.014x | | |
| P8 | SVT | 113.6 / 0 | 208.7 / 0 | 113.3 / 0 | 216.7 / 0 |
| | a | 125.6 / −0.26% / 1.173x | 218.4 / +0.62% / 1.034x | 123.1 / +0.32% / 1.075x | 225.5 / +0.59% / 1.028x |
| | **b (default)** | 130.7 / −0.11% / **1.180x** | 225.2 / +0.65% / **1.065x** | 128.4 / −1.22% / **1.283x** | 230.6 / +0.73% / **1.049x** |
| P10 | SVT | 214.4 / +14.94% | 429.6 / +47.60% | 229.7 / +24.42% | 429.0 / +28.92% |
| | a | 243.6 / +15.18% / 1.133x | 424.5 / +48.17% / 0.987x | 250.8 / +24.68% / 1.091x | 435.1 / +29.88% / 1.009x |
| | **b (default)** | 258.2 / +15.22% / **1.201x** | 417.7 / +48.35% / **0.971x** | 251.2 / +22.47% / **1.152x** | 441.4 / +29.68% / **1.025x** |
| P12 | SVT | 227.3 / +20.24% | 459.2 / +70.07% | 239.2 / +33.83% | 452.4 / +39.31% |
| | a | 264.0 / +20.13% / 1.167x | 475.1 / +70.35% / — | 273.1 / +33.39% / 1.144x | 456.6 / +40.31% / — |
| | **b (default)** | 283.8 / +20.27% / — (1.25x fps at +0.03% BD) | 449.6 / +70.44% / — (0.98x fps at +0.4% BD) | 286.1 / +30.86% / **1.212x** | 461.9 / +39.72% / — (1.02x fps at +0.4% BD) |

Reading:
- **Inheritance costs almost nothing in compression here:** −0.4% to +1.0% BD PSNR-Y across four clips and P5–P12.
- **High-bitrate content (park_joy, crowd_run) gains 13–28% at equal quality at P8–P12**, and 14–20% at P6–P7 on
  park_joy. There SVT P10 with the new defaults (258 fps at +15.2%) beats SVT P12 (227 fps at +20.2%) outright.
- **Low-bitrate content (pedestrian, rush_hour) is within ±5%**: +3–7% at P8, −3% to +3% at P10/P12, and −4 to −5% at
  P6 on rush_hour. Entropy coding is 1–3 ms per picture on these clips, so there was little to take off the chain.
- **The Metal ME lane, 0.96–1.01x on its own at P8–P12 (§6.7), is worth +1 to +19% on top of `a`** once the pipeline
  is CPU-bound instead of waiting on entropy coding (P10/P12 pedestrian: −2 to −5%).
- At P4 the same switch is slower (§8.4): there the P cores are the limit.

Defaults chosen from this: inheritance off and the Metal ME lane on (brain off) **from P8 up**; unchanged below
(P≤5: exact GPU HME, bit-identical to CPU-only; P6–P7: CPU ME). `METALAV1_GPU=0` restores upstream behaviour at every preset
(CPU-only, inheritance on), `METALAV1_ME_EXACT=1` keeps the exact, bit-identical mode (inheritance on),
`METALAV1_CDF_INHERIT=1` keeps inheritance with the GPU on; `METALAV1_CDF_INHERIT=0` forces it off at any preset;
`METALAV1_CDF_INHERIT_OFF_PRESET=N` moves the threshold. P6–P7 stay opt-in because the result there depends on the
content (+14–20% to −5%).

Check of the shipped defaults (no environment variables) against upstream behaviour, CRF 36, 600 frames, best of 2:

| Clip | Preset | Upstream behaviour (fps) | Default (fps) | Ratio | Bitstream size |
|---|---|---:|---:|---:|---:|
| park_joy ×3 | P8 | 120.0 | 136.4 | 1.14x | −1.98% |
| park_joy ×3 | P12 | 244.9 | 298.5 | 1.22x | −0.44% |
| pedestrian ×3 | P8 | 208.3 | 220.6 | 1.06x | +1.28% |
| pedestrian ×3 | P12 | 465.1 | 487.8 | 1.05x | +0.62% |
| park_joy | P4 | 40.7 | 42.4 | 1.04x | identical bitstream |

### 9.3 What this says about 20x, and about a GPU-resident encoder

- Fastest measured configuration: 284–298 fps (park_joy) to 450–490 fps (pedestrian) at 1080p, at P12 quality.
  That is 5–8x the fps of SVT P4 on the same clip, at +20% to +70% BD-rate relative to P8. 20x P4's fps would be
  840–1,280 fps.
- With the defaults at park_joy P12 the encoder uses 8.3 of 10 cores. Mode decision is ~19 ms of thread time per
  frame, entropy coding 5.5 ms per frame and strictly serial per picture.
- If the GPU did all of mode decision, prediction, transform, quantization, reconstruction and ME for free, the CPU
  would still spend ~7–8 ms per frame on entropy coding and the loop filters on park_joy: a ceiling of roughly
  700–900 fps on this machine's 6.8 P-core equivalents, before the GPU's own time. The Metal ME lane alone needs
  0.87 ms per frame back to back (§6.9) and a 1080p plane of inverse transforms 0.3 ms (§6.4); a full encode pass on
  the GPU is several ms per frame, i.e. a few hundred fps — the same order as the CPU path it would replace.
  A GPU-resident pass can therefore add to the CPU's throughput (both encoding at once), not multiply it.

---

## Phase 10 — Per-picture gate for entropy-context inheritance at P6–P7 (2026-12-08)

Same machine and build as §9 (3de5803 + working tree); AC power for the BD-rate runs. Twelve Xiph 1080p clips: the
four of §9 plus the first 300 frames of `ducks_take_off`, `in_to_tree`, `old_town_cross` (50 fps), `riverbed`,
`station2`, `sunflower`, `tractor`, `blue_sky` (25 fps).

§9.2 left P6–P7 opt-in because turning inheritance off there ranged from +20% to −5% with the content. The gate
decides per picture, when it enters the closed loop (picture manager), from the picture's own open-loop statistics,
so the decision is the same in every run: inheritance off iff `norm_me_dist` (mean 64x64 ME distortion, final after
ME) ≥ 11000 + 750 × (CRF − 24). CRF mode and 8-bit only; otherwise upstream behaviour. Active at the two presets
below the always-off threshold (P6, P7) when the GPU is on; `METALAV1_CDF_GATE=0` disables it,
`METALAV1_CDF_GATE_SCALE=<percent>` scales the threshold. With inheriting and non-inheriting pictures mixed, a
reference stays in the reference list until it is packetized, as upstream does.

Where the threshold comes from: a speed matrix over the 12 clips at CRF 24 and 36 (inheritance on vs off, P6–P12).
Turning inheritance off paid at P6 where the stream was above roughly 400 kbit per frame (park_joy, crowd_run,
ducks_take_off, riverbed at both CRFs; in_to_tree, old_town_cross, tractor, blue_sky at CRF 24 only), and the
threshold separates those cases by ME distortion. That matrix was taken on a machine in use and is noisy (single
cells off by ±20%), so it was only used for this ranking. **The threshold is fitted on the same 12 clips it is
evaluated on below; this is not a held-out result.**

### 10.1 BD-rate (`scripts/run_frontier_p10.sh`, 4 CRFs, every stream `dav1d` PASS)

BD PSNR-Y of the gated default against SVT at the same preset (CPU-only, upstream behaviour); `a` = inheritance
off for every picture, for comparison.

| Clip | P6 gate | P6 `a` | P7 gate |
|---|---:|---:|---:|
| park_joy | −0.33% | −0.36% | −0.28% |
| pedestrian | +0.06% | −0.29% | +0.04% |
| crowd_run | −0.02% | +0.04% | +0.23% |
| rush_hour | −0.05% | +0.91% | +0.03% |
| ducks_take_off | −0.16% | −0.16% | −0.31% |
| in_to_tree | +0.20% | +0.84% | −0.01% |
| old_town_cross | −0.53% | −1.07% | −0.73% |
| riverbed | +0.61% | +0.63% | +0.49% |
| station2 | 0.00% | +0.19% | 0.00% |
| sunflower | 0.00% | +0.03% | +0.02% |
| tractor | +0.02% | −0.34% | +0.08% |
| blue_sky | +0.09% | +0.21% | +0.15% |

Gate: −0.53% to +0.61%, mean ≈ 0. The fps column of that frontier run is not used: the machine was busy and
configs measured minutes apart differ by ±10% for identical work.

### 10.2 Speed (`scripts/ab_matrix.py`: variants interleaved, 4 rounds, best wall time; CRF 30)

Ratio to upstream behaviour (`METALAV1_GPU=0`); in brackets the change in bitstream size. `gate` = shipped default,
`gate + HME` = exact GPU HME also enabled at these presets (`METALAV1_HME_MAX_PRESET=7`), `a` as above. The first
run was stopped after seven clips (the laptop was discharging on a 30 W charger); the other five are in §10.3.

| Clip | Preset | Upstream fps | gate | gate + HME | `a` |
|---|---|---:|---:|---:|---:|
| park_joy | P6 | 73.6 | **1.117** (−1.7%) | 1.109 | 1.112 |
| park_joy | P7 | 84.2 | **1.135** (−1.9%) | 1.130 | 1.131 |
| ducks_take_off | P6 | 65.7 | **1.132** (−1.4%) | 1.137 | 1.120 |
| ducks_take_off | P7 | 66.3 | **1.136** (−1.4%) | 1.107 | 1.115 |
| crowd_run | P6 | 75.2 | **1.026** (−0.7%) | 1.039 | 1.012 |
| crowd_run | P7 | 85.8 | **1.096** (−0.7%) | 1.087 | 1.084 |
| pedestrian | P6 | 102.2 | 1.007 (+0.1%) | 1.003 | 0.990 |
| pedestrian | P7 | 136.6 | 0.992 (+0.3%) | 0.979 | 1.017 |
| rush_hour | P6 | 96.8 | 0.996 (0.0%) | 0.973 | 0.963 |
| rush_hour | P7 | 142.9 | 0.994 (−0.1%) | 0.965 | 1.014 |
| in_to_tree | P6 | 97.9 | 0.985 (0.0%) | 0.944 | 1.016 |
| in_to_tree | P7 | 113.9 | 0.994 (0.0%) | 0.952 | 1.018 |
| old_town_cross | P6 | 112.3 | 0.989 (0.0%) | 0.938 | 1.014 |

- High-bitrate clips: **+3% to +14%** at a BD-rate change of −0.3% to +0.2%. Low-bitrate clips: 0.985–1.007, where
  the gate keeps (almost) every picture on upstream behaviour; the ~1% is the Metal runtime's start-up on a
  300-frame encode (2–3 s), not encoding speed.
- Exact GPU HME at P6–P7 does not help on top (−4 to −6% on the low-bitrate clips, ±1–3% on the others); its
  default stays at P≤5.

### 10.3 Remaining clips and four held-out clips (100 W charger; same protocol as §10.2, `gate` and `a` only)

Held-out = never used for the threshold: `aspen`, `red_kayak`, `snow_mnt`, `touchdown_pass` (Xiph 1080p 29.97 fps
4:2:2 sources, first 220 frames converted to 4:2:0 with ffmpeg). BD = BD PSNR-Y of the gated default against SVT at
the same preset (4 CRFs, `dav1d` PASS); "=" = bitstream identical to upstream at CRF 30.

| Clip | | P6 gate | P7 gate | P6 `a` | P7 `a` | BD P6 gate / `a` | BD P7 gate |
|---|---|---:|---:|---:|---:|---:|---:|
| riverbed | fitted | **1.045** | **1.038** | 1.042 | 1.036 | (§10.1) | |
| station2 | fitted | 0.999 = | 0.979 = | 0.990 | 0.983 | | |
| sunflower | fitted | 1.015 | 0.990 | 1.018 | 1.001 | | |
| tractor | fitted | 0.996 | 1.008 | 1.015 | 1.034 | | |
| blue_sky | fitted | 0.988 | 0.988 | 1.013 | 1.006 | | |
| old_town_cross | fitted | 0.989 | 1.002 | 1.017 | 1.044 | | |
| aspen | **held out** | 0.983 | 1.002 | 0.998 | 1.015 | +0.07% / +0.42% | +0.09% |
| red_kayak | **held out** | **1.037** | **1.033** | 1.031 | 1.043 | +0.38% / +0.49% | +0.32% |
| snow_mnt | **held out** | 0.982 | 0.991 | 1.016 | 1.053 | +0.10% / **+3.62%** | 0.00% |
| touchdown_pass | **held out** | 0.999 | 0.996 | 1.009 | 1.015 | −0.11% / −1.29% | −0.30% |

- On the held-out clips the gate fires on one (red_kayak, ME distortion ~29.5k): +3–4% fps for +0.3–0.4% BD-rate.
  On the other three it keeps upstream behaviour: 0.98–1.00 (start-up of the Metal runtime on a 2 s encode; the
  station2 rows show the same 0–2% with byte-identical output) at |BD| ≤ 0.3%.
- It avoids a real loss: forcing inheritance off on snow_mnt costs +3.6% BD-rate at P6. It also passes up small
  gains (`a` is +1–5% faster on several low-bitrate clips at P7, and better in BD-rate on touchdown_pass).
- Net for P6–P7 over 16 clips: +3% to +14% on the five clips where the gate fires, −2% to +1.5% elsewhere.

### 10.4 The always-off default at P8–P12 on the held-out clips

Shipped defaults (inheritance off + Metal ME) against SVT at the same preset; single timed run per CRF (fps ±5%).

| Clip | P8 fps ratio / BD | P10 fps ratio / BD | P12 fps ratio / BD |
|---|---:|---:|---:|
| aspen | 1.03 / −0.65% | 1.00 / −2.1% | 0.97 / −3.6% |
| red_kayak | 1.09 / +0.11% | 1.07 / +0.8% | 1.08 / +0.8% |
| snow_mnt | 0.99 / **+2.76%** | 0.95 / +0.1% | 0.99 / −0.3% |
| touchdown_pass | 1.04 / −3.0% | 1.04 / −0.9% | 1.06 / −1.8% |

(BD columns at P10/P12 are differences of two BD-rates against SVT P8.) Three of four are neutral to positive; on
snow_mnt (static, grainy, 59–746 kbit per frame between CRF 42 and 24) P8 loses 2.8% BD-rate for no speed. Gating P8
with the P6–P7 rule removes that loss (−0.05%) but its ME-distortion predictor cannot tell snow_mnt (10.9k) from
touchdown_pass (11.4k) or pedestrian (9.6k), which gain; a better predictor of bits per frame is the open item.

---

## Phase 11 — ARM64 Bit-Exact Kernels, Lock-Free GPU Runtime, TPL EOB Gate & Stock v4.3.1 Head-to-Head (2026-12-08)

Apple M4 (4P+6E, 10-core GPU, 16 GB), macOS 27.2.1 (Darwin 27.2.0), Apple Clang 21.0.0 (`clang-2100.3.25.1`),
Release + ThinLTO + `-mcpu=native` on **both** pristine stock upstream SVT-AV1 `v4.3.1` (`-DMETALAV1_ENABLE=OFF`)
and MetalAV1 (`-DMETALAV1_ENABLE=ON`), buffered input (`--allow-mmap-file 0`). All 8/8 CTest suites pass
(incl. `metalav1_hme_exact` 82,158/82,158 window searches and `metalav1_decoder_match` `libdav1d` byte-exact);
every frontier bitstream verified `dav1d PASS`.

Changes measured here:
1. **Bit-exact ARM64 entropy coding & mode decision:** branchless range coder (`svt_od_ec_encode_cdf_q15`,
   `svt_od_ec_encode_bool_q15`, `svt_od_ec_encode_bool_eq_q15`), 4-lane NEON branchless `update_cdf` for `nsymbs=4`,
   compacted non-zero AC forward sign pass in `av1_write_coeffs_txb_1d`, ARM64 NEON `vqtbl4q_u8` port of
   AVX-512 `cost_coeffs_mid_raster_2d` (`eob >= 18`), and truly branchless `update_coeff_simple` in RDOQ (`full_loop.c`).
2. **Lock-free GPU runtime & lazy Metal init:** 4-slot thread-local frame caches with `retired` atomic flag in
   `SvtMetalMePipeline::fetch_sb_me` (eliminated ~50% of P12 `__psynch_mutexwait`) and `ExactHme::lookup` (with
   per-SB sequential cursor + stats-guarded atomics; eliminated `metalav1_hme_lookup` from top-15 P4 profile).
   Defaulted exact HME stage-2 (L1) off for encoder runs (`METALAV1_HME_L1=1` opt-in; on M4 stage-2 had ~95%
   `gpu not ready` and regressed P4 by −4.5%). Split env init from Metal device/PSO creation so presets with no GPU
   stage pay zero Metal startup overhead.
3. **Shader optimization (`svt_open_loop_me.metal`):** fused single-pass `zz_sad` + `hme_sad` + per-8×8 `max_s8`
   (eliminating a redundant 64×64 global read pass and 2 barriers) + double-buffered `tg_half64` (2× fewer search
   barriers): `metalav1_bench_svt_me` improved `1.003 → 0.981 ms/frame` (1,019 fps GPU-ME capacity).
4. **Mini-GOP TPL EOB CDF inheritance gate (`src_ops_process.c` / `enc_mode_config.c`):** accumulates TPL quantized
   `eob / coeff_slots × 10000` per mini-GOP (deterministic, resolution/bit-depth/RC-mode invariant). Fitted on the
   12 original clips: `2200` at P6–P7, `750` at P8–P9; P10–P13 stay always-off (where `snow_mnt` has ~0% BD delta).
   Opt-in wider GPU ME quality mode `METALAV1_ME_QUALITY=1` (`me>=8x4`, `l1>=6x3`).
5. **Guarded `full_loop.c` RDOQ check** (`#ifdef METALAV1_ENABLE`), confirming byte-identical output between
   pristine stock SVT-AV1 `v4.3.1` and MetalAV1 P4 / CPU-only encodes.

### 11.1 Head-to-Head vs Pristine Stock Upstream SVT-AV1 `v4.3.1` (3 Interleaved Rounds, Best Wall Time, CRF 30)

| Clip | Split | Preset | Stock v4.3.1 (fps) | MetalAV1 (fps) | Speedup | Size / Bitstream |
|---|---|---|---:|---:|---:|---|
| `real_park_joy_1080p` | fitted | P4 | 42.1 | **44.9** | **1.065x** | IDENTICAL (`c91a8dfe`) |
| `real_park_joy_1080p` | fitted | P6 | 72.9 | **82.7** | **1.135x** | −1.71% |
| `real_park_joy_1080p` | fitted | P8 | 104.5 | **124.8** | **1.195x** | −1.81% |
| `real_park_joy_1080p` | fitted | P10 | 199.5 | **247.1** | **1.238x** | −1.07% |
| `real_park_joy_1080p` | fitted | P12 | 212.0 | **263.5** | **1.243x** | −0.39% |
| `crowd_run_1080p50` | fitted | P4 | 46.7 | **49.2** | **1.054x** | IDENTICAL (`717f5b26`) |
| `crowd_run_1080p50` | fitted | P6 | 74.9 | **77.7** | **1.038x** | −0.73% |
| `crowd_run_1080p50` | fitted | P8 | 107.6 | **125.3** | **1.164x** | −2.22% |
| `crowd_run_1080p50` | fitted | P10 | 215.8 | **264.7** | **1.227x** | −4.15% |
| `crowd_run_1080p50` | fitted | P12 | 226.7 | **285.0** | **1.257x** | −2.74% |
| `real_pedestrian_1080p` | fitted | P4 | 63.2 | **65.7** | **1.040x** | IDENTICAL (`0e81e7d2`) |
| `real_pedestrian_1080p` | fitted | P6 | 102.0 | 99.8 | 0.978x | IDENTICAL (`db99a45f`) |
| `real_pedestrian_1080p` | fitted | P8 | 205.4 | **207.6** | **1.011x** | −0.05% |
| `real_pedestrian_1080p` | fitted | P10 | 390.0 | **408.7** | **1.048x** | −0.21% |
| `real_pedestrian_1080p` | fitted | P12 | 409.5 | **439.8** | **1.074x** | +0.00% |
| `snow_mnt_1080p` | **held out** | P4 | 91.6 | **92.5** | **1.010x** | IDENTICAL (`725a400b`) |
| `snow_mnt_1080p` | **held out** | P6 | 133.2 | 133.1 | 0.999x | IDENTICAL (`d0ec83c8`) |
| `snow_mnt_1080p` | **held out** | P8 | 214.4 | 199.6 | 0.931x | +0.37% |
| `snow_mnt_1080p` | **held out** | P10 | 435.8 | **438.9** | **1.007x** | −0.56% |
| `snow_mnt_1080p` | **held out** | P12 | 471.9 | **483.8** | **1.025x** | −0.08% |
| `red_kayak_1080p` | **held out** | P4 | 46.4 | **47.7** | **1.028x** | IDENTICAL (`24e07bbf`) |
| `red_kayak_1080p` | **held out** | P6 | 91.8 | **95.6** | **1.041x** | −0.32% |
| `red_kayak_1080p` | **held out** | P8 | 148.6 | **162.6** | **1.094x** | −0.38% |
| `red_kayak_1080p` | **held out** | P10 | 257.8 | **295.0** | **1.144x** | −0.21% |
| `red_kayak_1080p` | **held out** | P12 | 278.0 | **310.6** | **1.117x** | +0.29% |

### 11.2 CPU Work (`tools/pe_time`, CRF 30, Stock v4.3.1 vs MetalAV1 CPU-Only vs MetalAV1 Default)

| Clip | Preset | Stock v4.3.1 (instr / cycles) | MetalAV1 CPU-Only (bit-exact) | MetalAV1 Default (GPU) | Cycles Saved |
|---|---|---:|---:|---:|---:|
| `real_park_joy_1080p` | P4 | 589.4G / 157.2G | 578.6G / 155.3G (−1.2%) | **498.7G / 140.8G** | **−10.4%** (identical md5) |
| `real_park_joy_1080p` | P8 | 208.6G / 60.9G | 202.7G / 59.2G (−2.8%) | **176.0G / 54.5G** | **−10.5%** |
| `real_park_joy_1080p` | P12 | 97.7G / 28.8G | 97.1G / 28.2G (−2.1%) | **79.8G / 25.1G** | **−12.8%** |
| `real_pedestrian_1080p` | P4 | 617.4G / 162.7G | 614.4G / 163.2G (+0.3%) | **537.5G / 149.7G** | **−8.0%** (identical md5) |
| `real_pedestrian_1080p` | P8 | 160.3G / 47.6G | 157.0G / 47.3G (−0.6%) | **128.2G / 40.9G** | **−14.1%** |
| `real_pedestrian_1080p` | P12 | 76.6G / 24.3G | 75.8G / 24.0G (−1.2%) | **59.1G / 21.5G** | **−11.5%** |

### 11.3 4-CRF BD-Rate Impact of TPL EOB Gate & Opt-In `METALAV1_ME_QUALITY=1` (`frontier.py`, all `dav1d PASS`)

| Clip | Preset | Old Always-Off BD PSNR-Y | TPL EOB Gate (`750`) BD PSNR-Y | + `ME_QUALITY=1` BD PSNR-Y / SSIM-dB / XPSNR-Y |
|---|---|---:|---:|---:|
| `snow_mnt_1080p` (held out) | P8 | +2.76% | **+0.71%** (−74% loss) | **+0.57% / +0.39% / +1.32%** |
| `red_kayak_1080p` (held out) | P8 | +0.11% | **−0.13%** | **−1.06% / −0.51% / −0.61%** |
| `touchdown_pass_1080p` (held out) | P8 | −3.01% | −1.57% | **−2.47% / −2.24% / −1.59%** |
| `real_park_joy_1080p` | P8 | −0.07% | **−0.07%** | **−0.47% / −0.46% / −0.03%** |
| `real_pedestrian_1080p` | P8 | +0.61% | **−0.00%** | **−0.73% / −0.50% / −0.41%** |
| `crowd_run_1080p50` | P10 | −1.60% | **−1.60%** | **−5.17% / −7.14% / −6.81%** (`1.230x` equal-quality) |


## Phase 12 — Reference chain without the wait: primary-only wait, older-reference CDFs, MD priority (2026-12-21)

**§12.2–12.4 were measured on a Linux x86-64 host; §12.5 is the M4.** Xeon E5-2680 v3, AVX2 build of the host emulator tree
(`tools/host_emu`, `METALAV1_EMU_C_ONLY=OFF`), pinned to 10 cores of one socket, `--lp 4` (the M4's default level),
1080p, 130 frames, CRF 30. No Metal runs here: ME is on the CPU in every arm. The machine is shared; single cells carry
about ±5–10%. BD-rate depends only on the bitstream, so it carries over up to C/NEON/AVX2 kernel differences. The speed
numbers do not carry over: on the M4 entropy coding is faster relative to mode decision (§8 puts the ceiling of removing
it from the chain at +5% / +2% at P4). `scripts/bench_phase12.sh` is the Mac measurement.

### 12.1 What changed

1. **Wait for the primary reference only (bit-exact).** An inheriting picture starts from the CDFs of one reference, but
   upstream holds it until *all* its references are packetized. It now waits for that one. CQP/CRF only: with VBR/CBR the
   packetization of the other references also feeds rate control (short VBR clips changed output), so upstream's rule stays.
2. **Mode decision tasks by picture priority (bit-exact).** Decode order, non-reference pictures 8 positions back,
   instead of arrival order.
3. **One mode decision thread per core, up to 10 (bit-exact).** Upstream uses 6 at lp 4–5, 8 at lp 6.
4. **Inherit from an older reference (changes the bitstream).** Where the P6–P9 gate keeps inheritance on, the most
   recently decoded reference is skipped when choosing the primary one. Not used at P≤5, P10+, VBR/CBR or low delay.

### 12.2 BD-rate against upstream's inheritance (CRF 24/32/40/50, PSNR-Y / SSIM-dB, decoded with libdav1d)

| Clip | P6 older ref | P6 no inheritance | P8 older ref | P8 no inheritance | P10 older ref | P10 no inheritance |
|---|---:|---:|---:|---:|---:|---:|
| park_joy | +0.02 / −0.06 | −0.71 / −1.11 | −0.12 / −0.15 | −0.23 / −0.45 | −0.11 / −0.10 | +0.25 / +0.18 |
| crowd_run | −0.07 / −0.07 | −0.32 / −0.56 | −0.03 / −0.05 | +0.61 / +0.45 | −0.39 / −0.34 | −0.35 / −0.67 |
| pedestrian_area | −0.18 / −0.18 | −0.54 / −0.50 | −0.13 / −0.08 | +0.27 / +0.56 | −0.77 / −0.61 | +0.51 / +0.34 |
| snow_mnt | −0.21 / −0.21 | **+3.58** / +1.87 | +0.46 / +0.64 | **+2.35** / −0.01 | +0.25 / +0.21 | +0.62 / +0.62 |
| red_kayak | −0.07 / −0.04 | +0.44 / +0.08 | −0.04 / −0.11 | +0.42 / +0.10 | −0.14 / −0.21 | +0.45 / +0.05 |
| touchdown_pass | +0.23 / +0.30 | −1.14 / +0.22 | +1.03 / +1.51 | −1.74 / +0.60 | −1.20 / −0.66 | −0.45 / +0.92 |
| **mean** | **−0.04 / −0.04** | +0.22 / +0.00 | **+0.20 / +0.29** | +0.28 / +0.21 | **−0.39 / −0.28** | +0.17 / +0.24 |

Worst case for the older reference: touchdown_pass P8, +1.03%. Skipping two references (`METALAV1_CDF_LAG=2`) or lagging
reference pictures only gave no consistent advantage.

### 12.3 Speed against the previous defaults (best of 7 / median of 7, interleaved)

| Clip | P6 | P8 | P10 | P12 |
|---|---:|---:|---:|---:|
| snow_mnt | **1.122 / 1.045** | **1.210 / 1.217** | 1.012 / 1.004 | 1.007 / 0.980 |
| crowd_run | **1.105 / 1.073** | 0.999 / 1.012 | 1.015 / 1.034 | 1.012 / 0.963 |
| pedestrian_area | 1.042 / 0.989 | 0.996 / 1.091 | 1.037 / 0.984 | 1.020 / 0.997 |
| park_joy | 0.977 / 1.095 | 1.038 / 0.954 | 1.012 / 1.011 | 0.969 / 0.985 |

The gain is where inheritance stays on (low-bitrate content at P6–P9, which got nothing from §9). At P10+ inheritance was
already off and the change is neutral. At P4 the three bit-exact changes together measured 1.129 / 1.108 (snow_mnt),
0.981 / 1.070 (crowd_run) and 1.073 / 1.265 (red_kayak) against upstream's rules, best / median of 4.

The changes depend on each other: at park_joy P8 (`--lp 4`, best of 5) the older reference alone gave 1.09x with 6 threads
and 1.24x with 10, while 10 threads with upstream's waiting gave 0.89x.

### 12.4 Checks

`tools/host_emu/verify_cdf_wait.sh`: 1–3 are byte-identical to upstream's rules at P4/6/8/10, `--lp` 2/4/6, overlays,
tiles, low delay and VBR; 4 is deterministic and the encoder's reconstruction equals dav1d's output. `verify_me_gate.sh`
passes. ThreadSanitizer: no reports (P8, `--lp 4`).

### 12.5 Apple M4 (2026-12-22)

Release + ThinLTO, no PGO, default `--lp`, 130 frames 1080p, CRF 30, best of N interleaved rounds, on battery. A Linux VM
kept about one core busy throughout, so absolute fps is low. `thr0` is the shipped configuration with upstream's 6 mode
decision threads. Ratios against the previous defaults:

| Clip | P4 (N=3) | P6 (N=9) | P8 (N=9) | P10 (N=5) | thr0 P6 / P8 | size P6 / P8 |
|---|---:|---:|---:|---:|---:|---:|
| snow_mnt | 1.034 | **1.079** | **1.086** | 1.037 | 1.080 / 1.078 | +0.5% / +0.3% |
| touchdown_pass | — | **1.033** | 1.022 | — | 1.036 / 1.013 | +0.1% / −0.2% |
| pedestrian_area | — | 1.035 (N=5) | 1.033 (N=5) | 0.998 | — | +0.3% / −0.6% |
| park_joy | 1.027 | 0.996 | 1.008 | 0.995 | 0.990 / 1.009 | = |
| crowd_run | — | 0.997 (N=5) | 1.013 (N=5) | 1.012 | — | = |
| red_kayak | — | 0.999 | 1.008 | — | 0.998 / 1.008 | = |

- 2–9% where the gate keeps inheritance on, nothing where it is already off, no regression beyond 0.5%.
- The extra mode decision threads neither help nor hurt on the M4 (within 1%).
- A first 5-round pass showed park_joy P6 at 1.21x; 9 rounds gave 0.996x (the baseline had been disturbed: 62 vs 81 fps).
- MD5 on snow_mnt, park_joy and touchdown_pass at P4/6/8/10: with `METALAV1_CDF_LAG=0` identical to the previous
  defaults everywhere; the defaults are identical at P4 and P10 and gave the same output in three runs at every preset.

---

## Phase 13 — SVT-AV1 main (997cac9c) instead of v4.3.1 (2026-12-22)

**Compression** (Linux x86 host, rules of §12: AVX2 host build, `METALAV1_GPU=0`, `--lp 4`, six 1080p clips of 130 frames,
CRF 34/42/50/58, libdav1d decode). BD-rate PSNR-Y / SSIM against the previous submodule: P4 −0.98 / −1.02%, P6 −1.15 / −1.15%,
P8 −1.28 / −1.25%, better on every clip, CPU unchanged within noise. With `METALAV1_GPU=0 METALAV1_CDF_LAG=0` the output is
byte-identical to pristine 997cac9c at P4/6/8/10 on two synthetic clips. Upstream VBR is nondeterministic at `--lp` > 1 at
this commit.

**Speed** (Apple M4, GPU on, CRF 42, 130 frames, 5 runs, median fps):

| Clip | P4 old → new | P6 old → new |
|---|---|---|
| park_joy | 37.4 → 38.1 (1.018x) | 64.8 → 66.6 (1.029x) |
| red_kayak | 37.3 → 37.7 (1.009x) | 68.1 → 70.1 (1.029x) |
| pedestrian_area | 56.1 → 56.2 (1.002x) | 98.1 → 99.5 (1.014x) |
| touchdown_pass | 57.4 → 57.8 (1.008x) | 92.8 → 93.7 (1.010x) |

A few single runs were far slower (18-28 fps, cause unknown); the medians are unaffected.
