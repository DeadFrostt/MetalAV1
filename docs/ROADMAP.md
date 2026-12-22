# MetalAV1 Development Roadmap

This document tracks completed milestones, active work, known bottlenecks, experimental findings, and rejected approaches.

---

## Phase 0 — Research and Baseline Profiling [COMPLETED]

- [x] Clone and build upstream SVT-AV1 `v4.3.1` on Apple M4 (`Apple Clang 21.0.0`, full `NEON + DotProd + I8MM + CRC32`).
- [x] Audit upstream ARM64 SIMD coverage (`ASM_NEON`, `ASM_NEON_DOTPROD`, `ASM_NEON_I8MM`) and Apple M4 hardware capabilities.
- [x] Establish reproducible SVT-AV1 CPU baselines across 1080p (8-bit & 10-bit), 4K (8-bit), and high-motion content across Presets 2, 4, 6, 8, 10.
- [x] Profile SVT-AV1 with macOS `sample` (1 ms) and derive per-stage and per-function CPU breakdown.
- [x] Document research, Amdahl's law analysis, and heterogeneous architecture in `docs/ARCHITECTURE.md` (research notes kept separately).

### Key Phase 0 Findings
- SVT-AV1 `v4.3.1` already achieves `90–106 fps` (1080p P6) and `25.8 fps` (4K P6) on Apple M4 using `neon_i8mm` + `neon_dotprod`.
- `mode_decision_kernel` accounts for **62–69%** of active CPU time; open-loop `motion_estimation_kernel` accounts for **15.0–15.7%**; `tpl_disp` + `rest` + `cdef` add another **14.5–20.8%**.
- Reaching **2–3x** end-to-end speedup requires offloading the combined open-loop/frame-parallel stages (~30–36% CPU) **plus** GPU-accelerated priors/pruning and batched primitives that reduce `mode_decision_kernel` CPU load.

---

## Phase 1 — Metal Compute Proof of Concept [COMPLETED]

- [x] Establish repository layout, CMake build system (`.metal` -> `.air` -> `.metallib`, Objective-C++ runtime, C++/NEON baselines, tests, benchmarks), `AGENTS.md`, and `LICENSE`.
- [x] Implement Metal compute runtime (`metal_backend.mm`, `memory_manager.mm`, `command_queue.mm`, `scheduler.cpp`).
- [x] Implement native Metal shaders with exact dynamic threadgroup SRAM, 4-way horizontal sliding-window register reuse, and bit-exact IEEE-754 FP16 (`half4`) dual-issue ALU:
  - `src/metal/sad.metal` (batched SAD & SSD for 8-bit & 10-bit, block sizes 8x8, 16x16, 32x32, 64x64)
  - `src/metal/motion_estimation.metal` (batched full-pel block matching for 8-bit & 10-bit, plus SVT-AV1 64x64->8x8 85-partition full-pel ME using zero-barrier `simd_shuffle_xor`)
  - `src/metal/hierarchical_search.metal` (2-level GPU downsample + coarse-to-fine HME in a single command buffer)
- [x] Implement optimized ARM NEON + DotProd CPU comparison baselines (1-thread and 10-core persistent thread pool) plus direct link to upstream SVT-AV1 `svt_sad_loop_kernel_neon_dotprod`.
- [x] Implement automated correctness test suite (`tests/test_kernels.cpp`, 8/8 passing via CTest) verifying bit-exact equivalence across block sizes, 8-bit/10-bit, unaligned strides, frame edges, 64-bit SSD overflow, and deterministic tie-breaking.
- [x] Run reproducible CPU vs. Metal benchmarks on Apple M4 (`--iters 15`) and document verified results in `docs/BENCHMARKS.md`.

### Phase 1 Verified Results on Apple M4 (vs. 10-Core ARM NEON+DotProd, Wall-Clock)
- **SVT-SB64 85-Partition Open-Loop ME:** **3.25x** (1080p, 4.24 ms) and **3.66x** (4K, 16.95 ms) faster than 10-core NEON MT (**16–21x** vs 1T NEON).
- **10-bit Motion Estimation (16x16 R=16):** **2.60x–2.61x** faster than 10-core NEON MT (**13–14x** vs 1T NEON).
- **8-bit Motion Estimation (16x16/32x32 R=16):** **1.31x–1.43x** faster than 10-core upstream SVT-AV1 on GPU alone (up to **687 GPix/s**), and **2.35x–2.37x** in concurrent Hybrid CPU+GPU mode (**1,038 GPix/s** at 1080p!).
- **Phase 1 Exit Criteria Status:** **MET** (zero correctness mismatches; > 2.0x–3.66x wall-clock speedup on target motion estimation workloads including GPU overhead).

---

## Phase 2 — Motion Estimation Integration into SVT-AV1 [COMPLETED]

- [x] Add minimal, `#ifdef METALAV1_ENABLE`-guarded C-ABI hooks in `third_party/SVT-AV1/Source/Lib/Codec/{pd_process.c, me_process.c, motion_estimation.c}` and `Source/Lib/Globals/enc_handle.c` (runtime toggleable via `METALAV1_GPU=0|1`, clean CPU fallback).
- [x] Build dedicated SVT-AV1 open-loop Metal kernels (`src/metal/svt_open_loop_me.metal`): HME L0 (16x16, 1/16 res), HME L1 (32x32, 1/4 res), GPU-side HME reference pruning, `(0,0)` center selection, `SUB_SAD_SEARCH`, and direct Z-order 85-partition 64x64 ME output for single-`memcpy` CPU consumption.
- [x] Build integrated encoder binary `build/metalav1/bin/metalav1_enc` via CMake (`METALAV1_BUILD_ENCODER=ON`).
- [x] Validate AV1 bitstream compliance via independent `ffmpeg -c:v libdav1d` decoding (**7/7 PASS, 0 errors**) and measure 4-point BD-rate (`+0.517%` on 1080p Motion P4; `-0.58%` bitrate / `+0.034 dB` PSNR at P3).
- [x] Measure end-to-end FPS, CPU user time, GPU kernel time, RSS, PSNR, SSIM across 1080p/4K/8-bit/10-bit and profile remaining CPU hotspots (`sample` verified `-75.9%` CPU ME reduction: `15.7% -> 4.2%`).

---

## Phase 3 — Asynchronous Hybrid Pipeline [COMPLETED — BASELINE]

- [x] Build multi-frame-in-flight asynchronous GPU submission ring (`kMaxInFlightFrames = 24`) triggered non-blockingly from `pd_process.c` before `TASK_PAME` dispatch.
- [x] Implement LRU unified-memory plane cache (`kMaxCachedPlanes = 96`, `70–86%` cache hit rate, `~0.2 ms` upload at 1080p) and `MTLDispatchTypeConcurrent` multi-reference encoding (all active refs in parallel with only 2 GPU buffer barriers per frame).
- [x] Implement graceful CPU fallback under backpressure and runtime `METALAV1_MD_BOOST` thread tuning (empirically tested `0` vs `2` vs `4` on Apple M4; `0` optimal on 10-core M4 due to L2 cache locality).
- [ ] **Phase 3B Follow-up (before/alongside Phase 4):** Add GPU `pre-HME` + `me_8x8_cost_var` adaptive per-SB window shrinking to bring 4K P4 GPU kernel time down from `36.88 ms -> ~6 ms` and close the `+3.5–6%` bitrate gap on high-speed synthetic patterns.

---

## Phase 4 — Additional GPU Acceleration & Frontier Breakthroughs [PLANNED]

Updated after an internal design review — targeting **2.0x–2.5x+ at matched BD-rate** by moving the **Speed-vs-BD-Rate Pareto frontier**, not naive 1:1 kernel ports:

1. **Phase 4.0 — Real-World Measurement & Critical-Path Tracing [COMPLETED]:**
   - Downloaded real 375-frame Xiph 1080p natural clip (`pedestrian_area_1080p25.y4m`) and measured warm 3-run median upstream P2/P4/P6 baselines + 4-CRF RD curve (`+1.153%` BD-rate on P4).
2. **Phase 4.1 — Apple Silicon P/E Core Utilization & Chunked VOD [COMPLETED]:**
   - Implemented per-stage macOS QoS scheduling (`QOS_CLASS_USER_INITIATED` on P-cores for `svt-md`/`cdef`/`rest`/`dlf`; `QOS_CLASS_UTILITY` on E-cores for `svt-me`/`tpl`/`picana`/`ec`) in `svt_threads.c` (`METALAV1_QOS=0|1`).
   - Built zero-skip Y4M byte-offset chunked multi-instance VOD runner (`tools/metalav1_vod.py`) with lossless concat & `libdav1d` verification.
   - **Verified on real Xiph 1080p P4:** **+10.3% single-instance (`59.1 -> 65.2 fps`)**, **-16.0% CPU saved**, **+10.6% VOD (`65.4 fps`)**, `+0.012 dB` PSNR, 0 `dav1d` errors.
3. **Phase 4.2 — `VTMotionEstimationSession` (macOS 26+ Public API) Probe & Experimental Integration [COMPLETED]:**
   - Built standalone probe (`tools/probe_vt_me.mm`): measured `749 fps` (1080p) / `190 fps` (4K) hardware 16×16 MV estimation with `L008` pure-luma input & `(+85,-40)` multipass recovery at `~0.13 ms` CPU.
   - Wired async `VTMotionEstimationSession` -> narrow Metal SB64 refinement path (`METALAV1_VT_ME=1`) in `svt_me_pipeline.mm`.
   - **Key empirical finding:** Concurrent VT ME + Metal compute caused 4.4x GPU pipeline contention on base M4 (`7.0 ms -> 31.1 ms`), proving VT ME shares M4's GPU pipeline rather than running solely on isolated ANE. Kept opt-in (`METALAV1_VT_ME=1`); native Metal HME+ME remains default.
4. **Phase 4.3 — GPU TPL & Temporal Filtering (Quality-Buying Offload):**
   - Spend spare GPU capacity on richer open-loop TPL and stronger MCTF temporal filtering to buy BD-rate so faster presets match slower-preset quality.
5. **Phase 4.4 — RDOQ Reduction + SME2 Wiener `compute_stats`:**
   - Pre-transform zero-block SATD skip & RDOQ candidate filtering (attacks `#1` leaf `svt_aom_quantize_inv_quantize` / `svt_av1_optimize_b`).
   - Apple M4 SME2 `SMOPA` int16→int32/64 outer-product kernel strictly for Wiener `compute_stats` (`H += x · xᵀ` 49×49 Gram matrix — bit-exact, 1 thread per cluster).
6. **Phase 4.5 — Fused GPU Lookahead Brain V1 + V2 (`gpu_lookahead_brain.metal`) + 4K Adaptive ME + ThinLTO+PGO [COMPLETED]:**
   - **V1 + V2 Kernel:** Runs fused inside the existing ME command buffer (~0.25 ms/frame) extracting split gains, MV coherence, variance, Sobel anisotropy, and 4×4 Walsh-Hadamard Inter/Intra/Half-Pel SATD + ref-dominance margin. Default calibrated mask `0x27` (`0x37` for max speed).
   - **4K Adaptive `max-8×8-SAD` GPU ME:** Cut 4K P4 GPU kernel time -34% (`36.88 → 24.29 ms`), lifted 4K P4 `0.80x → 0.99x`, and cut 4K P6 synthetic bitrate delta `+6.04% → +0.95%`.
   - **Apple Clang ThinLTO + PGO (`scripts/build_pgo.sh`):** Trained across P2/P4/P6 on both CPU & GPU paths.
   - **Verified on Apple M4 (3-run medians, 0 `dav1d` errors):** **`1.18x–1.24x` vs LTO CPU** (`1.10x–1.16x` vs PGO CPU, **`-22%` to `-23.6%` CPU saved**) on held-out `park_joy` P4, and **`1.09x–1.12x`** (**`-17.7%` CPU saved**) on thermal-controlled interleaved `pedestrian` P4.
7. **Phase 4.6 — Latency-Gated GPU Loop Restoration / CDEF:**
   - Offload only if `os_signpost` confirms reference-chain critical-path latency win over CPU NEON.

---

## Phase 7 — Best Speed at Equal Quality [ACTIVE, adopted 2026-12-05]

Goal: on base M4, beat SVT-AV1's speed/BD-rate frontier — target P4-level BD-rate at ~1.5x SVT P4 speed — measured as
"equal-quality speedup": MetalAV1 fps divided by SVT fps interpolated (log-fps vs BD-rate, presets P2–P8) at the same
BD-rate. Rationale: Phase 6 measurements show GPU offload into SVT caps at ~1.1–1.3x at fast presets and a full
GPU-resident encoder is a multi-month, uncertain build; the GPU already wins at slow/medium presets.

**Milestone status (issue #4, 2026-12-07)** — target: P4-level BD-rate at ~1.5x SVT P4 fps on a base M4.

| Item | State | Measured / expected |
|---|---|---|
| Bit-exact GPU ME (7.2b) | pre-HME + HME L0 on GPU (measured 1.04–1.11x at P4); HME L1 stage 2 and off-thread enumeration implemented, verified byte-exact in the host emulator, **not yet measured on Apple Silicon**; integer full-pel search not started | ME was ~26% of P4 CPU → ≤ ~1.35x if all of it left the CPU |
| Exact TPL / LR / CDEF offload (7.3) | CDEF exact but slower (critical path, opt-in); LR not started (same critical-path problem); TPL not started (closed-loop over TPL's own recon, ~700 lines of SVT logic, ≤ 2% of P4 CPU) | together ≤ ~8% of P4 CPU → ≤ ~1.09x |
| Re-measure frontier, publish | tooling ready: `scripts/bench_chip.sh` (A/B of every exact path, md5-checked) and `scripts/run_frontier_p7.sh` | — |

| Fast presets (7.5) | entropy-context inheritance off + Metal ME lane, default from P8 | equal-quality 1.15–1.28x on high-bitrate clips, 0.97–1.07x on low-bitrate clips at P8–P12 (BENCHMARKS §9.2) |
| Exact CPU work in mode decision (7.4) | RDOQ with precomputed contexts enabled on Arm (NEON kernel added; default on) | measured 1.01–1.02x on its own; with exact HME 1.035–1.064x at P4, 1.02–1.03x at P6 (BENCHMARKS §8.5) |

Both ceilings multiply to well under 1.5x: with exact HME on, mode decision is 75.6% of busy P4 CPU (BENCHMARKS
§7.4). 1.5x at equal quality therefore needs mode-decision CPU time to drop as well — the profile's single hottest
leaf is `svt_aom_quantize_inv_quantize` (18.3%), an exact (bitstream-neutral) CPU target — or a different quality
trade (e.g. a faster preset whose BD-rate loss is bought back elsewhere), which the frontier metric already scores.
Next measurements, in order: `scripts/bench_chip.sh` on the M4 (does stage 2 arrive before ME reaches the blocks;
does `METALAV1_HME_ASYNC=1` turn P6+ positive), then the full-pel stage.

- [x] 7.1 Equal-quality speedup metric in `scripts/frontier.py` + baseline map (BENCHMARKS §7.1): MetalAV1 is ~1.0x (0.84–1.04x) at equal quality today.
- [x] 7.2a ME divergence measured (`METALAV1_ME_VERIFY`, BENCHMARKS §7.2): GPU MVs differ from SVT on 23–50% of partitions; HME centres on 43–54% of refs.
- [~] 7.2b **Bit-exact GPU port of SVT's open-loop ME.** Part 1 done (2026-12-06): **exact GPU pre-HME + HME level 0**
  (`src/metal/svt_sad_loop.metal`, `src/backend/svt_exact_hme.mm`, `include/metalav1/svt_hme_bridge.h`).
  Design: SVT's ME control flow stays on the CPU untouched; the picture-decision hook enumerates every window search
  SVT will make (window arithmetic copied from `prehme_core()` / `hme_level_0()`, zero-motion early exits and
  zz-based ref pruning predicted with SVT's own `get_zz_sad()` / `init_zz_sad()`), the GPU runs them as one batch, and
  `sixteenth_sad_loop()` looks each call up by its exact arguments. Any miss — or a GPU result not ready yet — runs
  the CPU kernel, which returns the same value, so the encode is **byte-identical to CPU-only SVT-AV1** regardless
  of timing. Prediction is exact at P4 (3,851,752 jobs, 3,851,752 used). Kernel: exact FP16 (≤ 2040 per lane
  between flushes), parity-split phases for sub-sampled SAD, strip/chunk-staged 6 KB tiles, 64-thread groups;
  ~200 G abs-diff/s sustained (4.1 ms/frame at P4 1080p). Measured (BENCHMARKS §7.3): **P4 1.04–1.11x, P2 1.05x
  at 0.00% BD-rate change** (identical md5); P6/P8 neutral, P10 −9% (job enumeration on the serial PD thread), so the
  default is on at P≤5 only. Tests: `metalav1_hme_exact` (57k window searches vs SVT C and NEON, 0 mismatches) and
  `metalav1_exact_me_encode` (encodes at P2/P4/P6/P10 byte-identical to CPU-only).
  Part 2 (2026-12-07): **exact GPU HME level 1** as a second GPU stage. Level-1 windows are centred on level-0
  results, so they are planned once stage 1 is back: the runtime (now platform independent,
  `src/backend/svt_exact_hme_core.cpp`; Metal executor in `svt_exact_hme.mm`) runs a per-picture planner on its own
  worker thread that replays SVT's `prehme_b64()` / `hme_level0_b64()` — the same functions, on a copy of the ME
  context, with the level-0 searches answered from stage 1 and the zero-motion state cached by the enumeration — and
  records the searches `hme_level1_b64()` makes instead of running them. Those are submitted as stage 2 to a 32x32
  variant of the kernel (`svt_sad_loop_u8_w32`); `hme_level_1_dedup()` looks them up like level 0. Release waits for
  a running planner, so it never touches a picture after its ME completed. Verified without a Mac by the host emulator
  (`tools/host_emu`, CPU executor): P2/P4/P5/P6 encodes byte-identical, and with `METALAV1_HME_WAIT=1` **100% of
  level-1 searches predicted** (0 misses; e.g. 19,120 of 19,120 on a 540p clip at P4). Needs on-device measurement:
  stage-2 latency vs. when ME reaches each block (`L1 ... gpu not ready` in `METALAV1_STATS=1`), and end-to-end fps.
  Also (opt-in, `METALAV1_HME_ASYNC=1`): **stage-1 enumeration off the picture-decision thread.** The PD hook only
  snapshots the PCS (shallow copy, so the worker sees exactly what the synchronous hook would) and the ME context; the
  enumeration, its zero-motion SADs and the submission run on the runtime's worker thread, under the same
  never-after-release rule as the planner. Emulator: byte-identical at P2–P6 with 0, 3 and 30 ms of simulated GPU
  latency, 100% predicted with `METALAV1_HME_WAIT=1`, ASan-clean. It trades PD-thread time for later GPU results (ME
  may reach a block first and run it on the CPU), so it is the candidate for P6+ but stays off until measured
  (`scripts/bench_chip.sh` A/Bs it).
  Remaining: the integer full-pel search (85-partition SADs around the final HME centre: a third stage planned from
  the level-1 results the same way), HME level 2 (full resolution; P≤1 only), TF (MCTF) ME and the dg-detector's L0
  search through the same lookup, kernel register blocking (est. ~2x: rows reused across vertical positions).
- [~] 7.3 Exact (quality-neutral) GPU offload of TPL / loop-restoration stats / CDEF search. Re-profiled with exact HME
  on (BENCHMARKS §7.4): these stages are now only 8.3% of busy CPU at P4 (CDEF 3.7%, LR 2.6%, TPL 2.0%), mode
  decision is 75.6%.
  - CDEF search done as an **opt-in** (`METALAV1_CDEF_EXACT=1`; `src/metal/svt_cdef_search.metal`,
    `src/backend/svt_exact_cdef.mm`): the DLF kernel submits the frame once its recon is final; the GPU reproduces
    `cdef_find_dir` + the 8-bit (bounded) filter + `compute_cdef_dist` exactly (incl. SVT's int32 wrap in the
    direction costs); encodes are byte-identical at P2/P4/P6/P10. Not a default: 0.95–0.97x end to end (Rejected
    Approaches).
  - Loop-restoration search: not started — it sits on the same reference-frame critical path as CDEF, so the same
    latency problem applies.
  - TPL: lookahead (off the critical path, like ME) but ≤ 2% of CPU at P4; low priority. Assessed 2026-12-07:
    `tpl_mc_flow_dispenser_sb_generic()` is closed-loop (intra/inter prediction from TPL's own reconstructed
    references, forward transform, quantisation, recon and rate estimation per 16x16), so an exact offload is a GPU
    port of all of that, for ≤ 2% — not worth it before ME and mode decision. What TPL does reuse is the open-loop ME
    results, so exact GPU ME already speeds the inputs it needs.
  - Biggest CPU lever now: mode decision. Single hottest leaf is `svt_aom_quantize_inv_quantize` (18.3% of busy CPU
    at P4, top-of-stack) — worth an exact NEON/algorithmic pass before more GPU offload.

- [x] 7.4a **What limits P4 on the M4 (2026-12-07, BENCHMARKS §8.1–8.4).** Measured with `tools/pe_time.c` (P/E
  core time, instructions, cycles) and `METALAV1_PIPE_TRACE=1` + `scripts/pipe_trace.py` (picture-level pipeline
  events). Findings: (1) the closed loop is a nearly serial chain of reference pictures — 16 of the 32 pictures of
  a mini-GOP, each waiting for the previous one's reconstruction *and* entropy coding; only 2.0 pictures are in mode
  decision on average. (2) A chain picture's mode decision is ~125 ms of P-core work on four P cores; the P cores
  are ~87% busy, and an E core is worth 0.46 P cores on this code. (3) So the encoder is bound by P-core work in
  mode decision of reference pictures. Removing E-core work (ME to the GPU) converts at about half its CPU share;
  thread placement (QoS classes, wavefront width, more pictures in flight) is already within noise of what the
  hardware allows; taking entropy coding off the chain has a +5% / +2% ceiling. Consequence for the plan: every
  percent of mode-decision CPU removed from reference pictures is about a percent of fps, and that is where exact
  work should go next (RDOQ is 13% of busy CPU and still branch-bound; coefficient cost estimation 4–5%).
- [x] 7.4b **RDOQ with precomputed contexts on Arm.** `svt_av1_optimize_b()` had a faster path that SVT-AV1 v4.3.1
  built for x86 only (`SVT_X86_ONLY_KERNEL_PATHS`), because the context kernel it needs had no Arm version. Added
  `svt_av1_get_nz_map_contexts_2d_rows_neon` (ASM_NEON/encodetxb_neon.c, `METALAV1_ENABLE`-guarded) and enabled the
  path on Arm (`METALAV1_RDOQ_NZ_CTX=0` to disable). Byte-identical encodes (40/40 pairs across P2–P10, 8/10-bit,
  CRF 20/40), CTest `metalav1_rdoq_ctx_exact` (4.0 M contexts, 0 mismatches), +1–2% fps, −1.2 to −1.6% cycles.
  Upstream main now carries the same Arm kernel and enables it via `SVT_RDOQ_2D_CONTEXTS` (a54f54f3), so the
  MetalAV1 patch keeps only the `METALAV1_RDOQ_NZ_CTX` runtime override and the branchless coefficient update.
  The other five x86-only paths (MDS0 source-variance context, full-pel window variance, temporal-filter source
  variance, fused TPL 16x16 N4 residual transform, grouped deblocking edges) need kernels that exist only for
  AVX-512 / AVX2 and sit in small parts of the profile (all variance kernels ~2.4% of busy CPU, deblocking ~1%,
  TPL ~2%); not ported.

- [x] 7.5 **Fast presets: entropy coding off the reference chain (2026-12-08, BENCHMARKS §9).** At P8–P12 on
  high-bitrate content a reference picture's single-threaded entropy coding takes longer than its mode decision
  (15 ms vs 11 ms at layer 0, park_joy P12), and dependents wait for it only to inherit its final CDFs. Starting
  every frame from the default CDFs (`METALAV1_CDF_INHERIT=0`, i.e. `frame_end_cdf_update_mode = 0`) costs −0.4% to
  +1.0% BD-rate and removes that wait; the pipeline is then CPU-bound and the Metal ME lane, neutral before, pays.
  Measured at equal quality against SVT's own P5–P13 curve, four clips (two held out), all streams `dav1d` PASS:
  **1.18x–1.28x at P8, 1.15x–1.25x at P10–P12 on high-bitrate clips (park_joy, crowd_run); 0.97x–1.07x on
  low-bitrate clips (pedestrian, rush_hour)**. Default from P8 up (inheritance off + Metal ME, brain off); opt-in at
  P6–P7, where it ranges from +20% to −5% with the content. Not bit-exact with upstream by construction.
  **Gate at P6–P7 (2026-12-08, BENCHMARKS §10):** per picture, inheritance off iff its mean 64x64 ME distortion ≥
  11000 + 750 × (CRF − 24) (deterministic: the picture's own lookahead statistics; CRF mode, 8-bit). Default on
  with the GPU. Measured: +3% to +14% fps on high-bitrate clips (park_joy, ducks_take_off, crowd_run), 0.985–1.007
  on low-bitrate clips, BD-rate −0.5% to +0.6% over the 12 clips the threshold was fitted on. Four held-out clips
  (§10.3): fires on one (+3–4% fps, +0.4% BD), keeps upstream behaviour on three (0.98–1.00, |BD| ≤ 0.3%), and
  avoids a +3.6% BD loss that forcing inheritance off causes on snow_mnt. Open: (1) the always-off default at P8
  loses 2.8% BD-rate on snow_mnt (§10.4) and ME distortion cannot separate it from clips that gain — needs a
  better deterministic predictor of bits per frame (e.g. TPL statistics); (2) other resolutions and 10-bit;
  (3) skip the Metal runtime start-up when a preset uses no GPU stage (0–2% on short encodes).
- [ ] 7.6 **Status against the 20x goal (2026-12-08).** Fastest measured: 284–490 fps 1080p at P12 quality, 5–8x
  SVT P4's fps. A GPU-resident encode pass is bounded by entropy coding + loop filters on the CPU (~700–900 fps on
  park_joy if the GPU were free) and by GPU time of the same order as the CPU path it replaces (BENCHMARKS §9.3);
  it can add to CPU throughput, not multiply it. 20x at equal quality is not reachable on a base M4.

## Handoff — state on 2026-12-08 and what to do next

Read this section first. Evidence for every number is in `docs/BENCHMARKS.md` §8–§11.

### Where things stand

- Branch `gpu-exact-me-l1-and-offloads`. Latest work (2026-12-08, BENCHMARKS §11): bit-exact ARM64 entropy coding
  (branchless range coder + NEON `update_cdf` + compacted non-zero AC sign pass), ARM64 NEON `cost_coeffs_mid_raster_2d_neon`,
  branchless RDOQ `update_coeff_simple`, lock-free thread-local caches for both `fetch_sb_me` and `ExactHme::lookup`,
  exact HME stage-2 defaulted off (measured −4.5% on M4 due to ~95% `gpu not ready`), lazy Metal init, fused single-pass
  `svt_open_loop_me.metal`, mini-GOP TPL EOB CDF inheritance gate (P6–P7 `>=2200`, P8–P9 `>=750`, resolution/bit-depth/RC
  invariant), opt-in `METALAV1_ME_QUALITY=1`, and verified head-to-head against pristine stock SVT-AV1 `v4.3.1`
  (these measurements predate the submodule move to upstream main 997cac9c).
- Shipped behaviour with the GPU on (no environment variables):

  | Presets | ME | Entropy-context inheritance | Bitstream vs stock SVT-AV1 v4.3.1 |
  |---|---|---|---|
  | P≤5 | exact GPU HME L0 (L1 opt-in) | on | **identical** (verified vs stock v4.3.1) |
  | P6–P7 | CPU (zero Metal startup) | mini-GOP TPL EOB gate (`>= 2200`); from the second-newest reference where on | differs (identical where gate stays out with `METALAV1_CDF_LAG=0`) |
  | P8–P9 | Metal ME lane only when inheritance is off (TPL-EOB-gated, 2026-12-21), CPU ME otherwise; brain off | mini-GOP TPL EOB gate (`>= 750`) | differs where the lane runs (cuts `snow_mnt` P8 BD loss −74%); CPU-ME mini-GOPs identical to stock with `METALAV1_CDF_LAG=0` |
  | P10–P13 | Metal ME lane, brain off | off | differs |

  `METALAV1_GPU=0` and `METALAV1_ME_EXACT=1` give upstream behaviour and byte-identical output to stock SVT-AV1
  (v4.3.1 for the historical runs below; main 997cac9c is verified byte-identical with `METALAV1_CDF_LAG=0`) at every preset.
- Measured gains vs pristine stock SVT-AV1 `v4.3.1` (ThinLTO + `-mcpu=native`, BENCHMARKS §11):
  P4 **1.01–1.065x** (bit-identical, −8 to −10.4% CPU cycles); P6 **1.04–1.135x** on high-bitrate clips, 0.98–1.00x elsewhere;
  P8 **1.09–1.195x** on high-bitrate clips (`snow_mnt` P8 BD loss reduced from +2.76% → +0.71%, `pedestrian` +0.61% → 0.00%);
  P10–P12 **1.12–1.257x** on high-bitrate clips (up to **−4.15% smaller / −5.17% BD with `ME_QUALITY=1`**), **1.01–1.074x** on low-bitrate clips.
- Fastest measured: up to **484 fps** (CRF 30) / **618 fps** (CRF 42) at 1080p P12. **20x–50x at equal quality is physically
  unreachable on a base M4** (7.6, BENCHMARKS §9.3); even pure AV1 CABAC entropy coding has an ~8–10 cycle/symbol serial `rng`
  dependency floor (~700–900 fps ceiling across all cores on `park_joy` if every other stage were 0.00 ms).
- 2026-12-21 (host emulator only — **not yet measured on Apple Silicon**): **approximate-ME TPL-EOB gate** (next step 3).
  At P8–P9 the approximate Metal ME lane is now submitted from the picture manager, after
  `svt_aom_metalav1_cdf_gate()`, and only for pictures whose CDF inheritance is off. Mini-GOPs where the gate keeps
  inheritance on (low TPL EOB density: static/grainy, low-bitrate content such as `snow_mnt` CRF 30–42) run SVT's own CPU
  ME and never reach the approximate-ME bridge, so no Metal device is created for them and their output is byte-identical
  to CPU-only SVT-AV1. `METALAV1_ME_EOB_GATE=0` disables the gate; `METALAV1_ME_EXACT=0` (explicit approximate ME)
  bypasses it; P10+ is not gated. Why the picture manager: lookahead's TPL EOB stamp is only final there — on the
  picture-decision thread the current mini-GOP's `metalav1_mg_eob_x10000` is still 0 (verified in the emulator), so the
  current mini-GOP's own EOB can be used and no "previous mini-GOP" lag is needed. Verified on the host emulator by
  `tools/host_emu/verify_me_gate.sh` (8/10-bit, CRF/VBR, P8/P9/P10, mixed low/high mini-GOP clip, env overrides; gated
  P8 output deterministic and == `METALAV1_GPU=0`); `verify_emu.sh` exact-HME checks still pass.
- 2026-12-21 (host only, `bash -n` checked): benchmark/verification scripts brought in line with the Phase 11
  defaults. `scripts/build_pgo.sh` no longer forces `METALAV1_BRAIN=1` at P6/P8 (the brain is off by default at every
  preset since Phase 11; the old training profile was collected on brain-on code that default encodes never run) —
  the GPU arm now trains the shipped defaults. `scripts/bench_chip.sh`'s "+ L1" variants and stats explicitly set
  `METALAV1_HME_L1=1` (level 1 is opt-in since Phase 11; previously they silently duplicated stage 1);
  `scripts/run_frontier_p10.sh`'s `k_p6` variant does the same; `scripts/verify_exact_me.sh` also checks HME+L1
  byte-identity. Not yet run on Apple Silicon.
- 2026-12-21 (host emulator, Linux x86-64 C kernels; **not yet measured on Apple Silicon**): thread-overhead groundwork
  for next step 2. `tools/host_emu/lock_count.c` (LD_PRELOAD counter) on a 1080p clip, P10, `--lp 4`, 8 frames showed
  ~28k `pthread_mutex_lock` calls per encode (~3.5k/frame): `assign_enc_dec_segments` ~27%, the per-64x64 ME
  completion counter ~13%, TPL segment assignment + TPL bookkeeping ~14%, SVT system-resource FIFOs/muxing queue ~45%.
  Replaced the ME and TPL completion mutexes with `__atomic_add_fetch(..., __ATOMIC_ACQ_REL)` counters and the
  enc-dec/TPL segment-assignment mutexes with atomic dependency decrements + `__atomic_fetch_add` on
  `current_seg_index` (all `#ifdef METALAV1_ENABLE`, original code kept in `#else`). Mutex lock/unlock pairs per
  encode fell ~50% at P8/P10/P12 (P8 34,199 → 15,742; P10 28,153 → 13,514; P12 27,757 → 13,192), semaphore calls
  unchanged; ~93% of the remaining locks are the system-resource FIFOs/muxing queue. Emulator output is byte-identical
  to the pre-change build across 10 clip/preset configs (P4–P12, 8/10-bit, 360p/1080p), across `--lp 2/4/6` and
  repeated runs; ASan and TSan clean; `verify_me_gate.sh` 16/16. Wall time on the x86 C-only emulator is unchanged
  within noise (kernel time is only ~3% of CPU there), so whether the halved mutex count matters on M4's default
  `lp 4` (~60 threads) still needs the Mac profile.

- 2026-12-21 (Linux x86 AVX2 host; M4 on 2026-12-22): **Phase 12, reference chain without the
  wait** (BENCHMARKS §12). Bit-exact at every preset: an inheriting picture waits for the entropy coding of its primary
  reference only (upstream: all references), mode decision tasks are served by picture priority, one mode decision thread
  per core up to 10. At P6–P9, pictures the TPL EOB gate keeps inheriting now inherit from the second-newest reference:
  −0.04% (P6) / +0.20% (P8) mean BD-rate over six clips, so **P6–P9 output no longer matches stock where the gate stays
  out** (`METALAV1_CDF_LAG=0` restores that). On the M4 (§12.5): snow_mnt 1.08x / 1.09x at P6 / P8, touchdown_pass and
  pedestrian_area 1.02–1.04x, the other three clips and P10+ neutral.
  Switches: `METALAV1_CDF_WAIT_ALL`, `METALAV1_CDF_LAG`, `METALAV1_MD_PRIO`, `METALAV1_MD_PRIO_LEAF`,
  `METALAV1_MD_THREADS`.

### Known weak spots

1. `snow_mnt` P8 at CRF 30 measured `0.93x` on the short 220-frame clip when the TPL EOB gate kept CDF inheritance on while
   Metal ME still initialized and ran. Addressed in code by the approximate-ME TPL-EOB gate above (host-emulator verified);
   the ~7% recovery and the effect of moving high-EOB submission from picture-decision pre-submission to the picture manager
   are **not yet measured on Apple Silicon**.
2. 10-bit and 4K end-to-end validation of the TPL EOB gate thresholds (`2200` / `750`) is still pending. Emulator checks
   (2026-12-21) show TPL EOB density is computed for 10-bit and VBR and the gate fires there, but the density is **not
   resolution-invariant** even though the thresholds do follow the TPL dispenser block size (P6–P7: `dispenser_search_level`
   0, 16x16 blocks, `2200`; P8+: level 1, 32x32 blocks, `750`; `synth_blk_size` is only the synthesizer block size and is
   not the right discriminator). Same synthetic clips at P8 CRF 30: moving `testsrc2` + temporal noise (`alls=24`) gave
   density ~4010 at 640x360, ~1006 at 1080p and ~998 at 4K, while `mandelbrot` gave ~880–1041 at 640x360 vs ~177–219 at
   1080p (32 frames) and ~75–137 at 4K (8 frames; warm-up matters too). Part of the sub-480p gap is in the metric itself:
   `pf_shape` is `N2_SHAPE` there vs `N4_SHAPE` at 720p+, so the slot denominator (`tx_pix_num >> pf_shape`) is 2x larger;
   the rest is bits-per-pixel at the same CRF. 10-bit densities on the same synthetic clip were slightly lower than 8-bit
   (`mandelbrot` 360p: ~644–906 vs ~880–1041), so an 8-bit-fitted threshold may keep inheritance on more often at 10-bit.
   VBR gate decisions worked in the emulator. Needs Apple Silicon BD-rate runs at 10-bit, sub-480p and 4K before any
   threshold is changed.
3. PGO (`scripts/build_pgo.sh`) has not yet been re-trained on top of the Phase 11 kernels and defaults.

### Next steps, in order

0. **Phase 12 is measured on the M4** (§12.5: +2–9% where inheritance stays on, neutral elsewhere). Open: re-fit the P6–P9
   gate now that keeping inheritance costs less speed.
1. **Re-run `scripts/build_pgo.sh`** on the Phase 11 tree and measure the full P4–P12 frontier. The script was fixed
   (2026-12-21) to train the shipped defaults (stale `METALAV1_BRAIN=1` override removed); it still has to run on a Mac.
2. **Thread overhead at fast presets:** profile semaphore / dispatch overhead (`!2659` cooperative single-thread dispatch;
   v4.3.1 already carries `CONFIG_SINGLE_THREAD_KERNEL` for `--lp 1`, the open question is default `lp 4` at P8–P12).
   Host-emulator groundwork done 2026-12-21 (above): per-block ME/TPL completion mutexes and segment-assignment
   mutexes replaced with atomics, ~50% fewer mutex calls at P8–P12, byte-identical, ASan/TSan clean; ~93% of the
   remaining locks are the system-resource FIFOs/muxing queue. Next: sample `__psynch_*` / `semaphore_*` on the M4 to
   see whether those remaining FIFO locks are actually hot, and whether cooperative dispatch for default `lp 4` pays.
3. **Skip approximate Metal ME on low-EOB mini-GOPs at P8–P9** — implemented 2026-12-21, host-emulator verified
   (`tools/host_emu/verify_me_gate.sh`); remaining: A/B on Apple Silicon (`scripts/ab_matrix.py`, `snow_mnt` P8 CRF 30–42
   plus the high-bitrate P8–P9 clips) to confirm the `snow_mnt` recovery and that submitting from the picture manager
   instead of picture-decision pre-submission keeps the high-EOB gains.
4. **Validate TPL EOB gate on 10-bit, VBR, and 4K clips.** Emulator functional checks done 2026-12-21 (10-bit and VBR
   gate decisions work; `verify_me_gate.sh` covers 8/10-bit and CRF/VBR); found the resolution dependence above. Still
   needs Apple Silicon BD-rate runs, and a decision on whether `pf_shape`/bit-depth/resolution need separate thresholds.
5. **Parked: GPU-resident encode pass (6.6).** Do not start it expecting a multiple; see the research below.

### External research (2026-12-08)

| Source | What it is | What it tells us |
|---|---|---|
| github.com/7drien/av1forGPU | Full AV1 *video* encoder in CUDA (hierarchical GOP, ME and mode decision on the GPU, CPU writes the bitstream), RTX 3060 Ti | By its own table: files about SVT P8 size, **7–47% slower than SVT P8**. The closest thing to our 6.6 plan, on a much stronger GPU, does not beat the CPU encoder. |
| github.com/maddog107/av1gpu | AV1 *still image* (AVIF) encoder entirely on an NVIDIA GPU, entropy coding included | ~12x libaom on 16 threads at equal size. Works because independent images in flight hide the wavefront's serial dependencies; video has the reference chain instead. |
| github.com/trprkkk/x265-GPU-accelerated | GPU ME candidates for x265, CPU keeps all decisions | ~1.3x only with exhaustive search, ~30% slower at preset medium. Same pattern as our ME offload. |
| IISWC 2023, "Do Video Encoding Workloads Stress the Microarchitecture?" (lca.ece.utexas.edu/pubs/IISWC_2023_DoVideo.pdf) | Microarchitectural profile of SVT-AV1 | AV1 is slow because of instruction count, not microarchitectural inefficiency; branch misprediction is the largest single component. Matches RDOQ (7.4a). |
| doi.org/10.1117/1.jei.31.3.033040 | Frame-parallel multithreading in libaom | 31% less encode time for 1.17% BD-rate by breaking cross-frame dependencies, including CDF updates. Same lever as 7.5. |
| libaom `cdf-update-mode`, `disable_cdf_update_non_reference_frame` | Partial CDF update modes | Basis of next step 1. |
| SVT-AV1 merge requests !2641, !2679, !2683, !2787, !2659; CHANGELOG 3.1–4.x | Arm kernels that were C-only; single-thread dispatch | Basis of next steps 2 and 3. |
| tnzr.org/sme, github.com/tzakharko/m4-sme-exploration | M4 SME measurements | One SME unit per core cluster, confirmed independently. |
| Apple platform state, late 2026 | VideoToolbox encoder list | No Apple chip encodes AV1 in hardware (decode only from M3 / A17 Pro). |

### How to work on this machine

- Build: AGENTS.md §4 into `build/metalav1` (Release, ThinLTO). `build/` is not committed and was lost once; clips
  must be re-downloaded from media.xiph.org/video/derf/y4m/ into `build/test_clips/`:
  `real_park_joy_1080p.y4m` = first 250 frames of `park_joy_1080p50` (`head -c $((36 + 250*3110406))`),
  `real_pedestrian_1080p.y4m` = `pedestrian_area_1080p25`, `loop3_*` = that clip three times, first 300 frames of
  `ducks_take_off`, `in_to_tree`, `old_town_cross`, `riverbed`, `station2`, `sunflower`, `tractor`, `blue_sky`,
  full `crowd_run_1080p50` and `rush_hour_1080p25`; held-out: first 220 frames of `aspen`, `red_kayak`, `snow_mnt`,
  `touchdown_pass` (`*_1080p.y4m`, 4:2:2 sources: convert with `ffmpeg -pix_fmt yuv420p -strict -1`).
  Reference md5s (P4, CRF 30, `METALAV1_GPU=0`): park_joy 250 f `c91a8dfe`, pedestrian 375 f `4c7dee86`.
- Tests: `ctest --test-dir build/metalav1` (8 tests, ~55 s).
- Speed: `scripts/ab_matrix.py` (interleaved, best of N — use this, not single runs: the desktop adds ±10%).
  CPU work: `tools/pe_time.c` (cycles). BD-rate: `scripts/frontier.py`, `scripts/run_frontier_p9.sh`,
  `scripts/run_frontier_p10.sh`; trust their BD columns, not their fps columns, unless the machine is idle.
  Pipeline latency: `METALAV1_PIPE_TRACE=1` + `scripts/pipe_trace.py` (`MAV1G` lines carry the gate's inputs).
- **Power:** the benchmarks hold ten cores and the GPU at full load. On a 30 W charger the battery drains; use
  ≥ 60 W or expect to stop.
- Switches: `METALAV1_GPU`, `METALAV1_ME_EXACT`, `METALAV1_CDF_INHERIT`, `METALAV1_CDF_INHERIT_OFF_PRESET`,
  `METALAV1_CDF_GATE`, `METALAV1_CDF_GATE_SCALE`, `METALAV1_HME_MAX_PRESET`, `METALAV1_HME_L1`,
  `METALAV1_RDOQ_NZ_CTX`, `METALAV1_BRAIN`, `METALAV1_STATS`, `METALAV1_PIPE_TRACE`.
- After editing inside `third_party/SVT-AV1/`: `scripts/sync_svt_patch.sh` (the submodule itself is not committed).
- `AGENTS.md` and `docs/RESEARCH.md` are in `.gitignore`: they exist only on this machine.

## Phase 6 — "Fastest AV1 on Apple Silicon": Frontier Measurement + GPU-Resident Fast Lane [PAUSED 2026-12-05]

Target (set 2026-12-05): **450–600 fps 1080p at BD-rate <= SVT P12** (fast tier) and **1.5–2x over P4 at matched BD-rate** (quality tier). 50x over P4 at equal quality is physically out of reach on M4 (~0.44 ms/frame incl. entropy coding) and will not be claimed.

- [x] **6.0 Measurement:** `ffmpeg` + `dav1d` installed; `scripts/frontier.py` (wall-clock fps, PSNR/SSIM/XPSNR, 4-CRF BD-rate, Pareto flag, dav1d + frame-count gate) and `scripts/run_frontier_sweep.sh`. Results in `docs/BENCHMARKS.md` §6.1–6.2.
- [x] **6.1 Chunked VOD:** `tools/metalav1_vod.py --align N` (GOP-aligned chunks). 1.82x at P10 on `pedestrian` (357 fps), neutral on `park_joy`.
- [x] **6.2 GPU recon core (milestone 1 of the GPU-resident fast lane):** `src/metal/av1_recon.metal` — batched normative inverse transform + recon, all 19 TxSizes × legal TxTypes, 8/10-bit, one command buffer for mixed sizes. 1-D butterflies generated mechanically from upstream (`tools/gen_metal_inv_txfm.py` -> `src/metal/av1_inv_txfm_1d.h`). `tests/test_recon.cpp`: **610/610 bit-exact** vs SVT normative C (incl. out-of-range fuzz) and vs shipped NEON / dav1d (conformant ranges).
- [~] **6.3 Recon kernel performance:** done — 32-bit butterflies on GPU (exact for bd <= 10, proof in `av1_inv_txfm_1d.h`; 12-bit rejected by the API), per-TxSize pipelines via Metal function constants (lazy, cached), padded threadgroup rows (no bank conflicts), coalesced coefficient staging. Back-to-back GPU time per 1080p luma plane, realistic mix: **0.32 ms (8-bit) / 0.34 ms (10-bit)**, down from 0.63 ms; the mixed 8-bit run beats single-threaded NEON 2.9x and mixed 10-bit beats 10-thread NEON 1.3x on wall time. Measured floor: ~0.02 ms GPU and ~0.22 ms CPU-side sync per submission. Remaining: 64-point sizes (~4 Gpix/s, register-bound with one thread per 64-pt row), and a `MTLBinaryArchive` so the ~20 s first-use pipeline specialization is paid once per install, not per process.
- [~] **6.4 GPU intra predictors:** part 1 done — `src/metal/av1_intra.metal`: DC / DC_TOP / DC_LEFT / DC_128, V, H, SMOOTH, SMOOTH_V, SMOOTH_H, PAETH, all 19 sizes, 8/10-bit; `tests/test_intra.cpp` **190/190 bit-exact vs SVT C and SVT NEON**, including a Paeth tie regime. Mutation-tested: deliberately broken Paeth tie order, Smooth rounding and DC rounding are each caught (63–151 failures). Note: Paeth's L-vs-T tie order is provably unobservable (when |L−TL| == |T−TL| with L ≠ T, TL is strictly closer). Remaining: directional modes (D45..D203 + angle delta) with intra edge filter / upsampling, CfL, filter-intra, palette, and edge construction from reconstructed neighbours (availability + extension rules).
- [x] **6.4b Directional intra + edge prep:** `av1_intra_dr_{u8,u16}` (zones 1/2/3, 90/180, upsampled edges) and `av1_intra_edge_prep` (corner filter, 3 edge-filter strengths, 2x upsample, upstream op order). `tests/test_intra.cpp` now **236/236**: all 19 sizes × 56 angles × legal upsampling, 8/10-bit, vs SVT C and NEON; 3,200 random edge-op sets. Found: SVT's 8-bit NEON upsample writes a full vector past the defined output [-2, 2·sz−2] for sz = 4 and 12 (scratch only, never read); the C comparison stays strict. Also fixed a latent shim bug: SVT's C references call RTCD helpers (`svt_memcpy`), so RTCD is now initialised before any reference call.
- [x] **6.0b Input-path fix:** SvtAv1EncApp's macOS mmap reader serialized fast presets (main thread 100% in page faults). Buffered input is byte-identical and gives 1.1–2.6x at P8–P12; now the default in MetalAV1's build. All comparisons use it on both arms (BENCHMARKS §6.5–6.6).
- [~] **6.3b GPU ME off the critical path at fast presets (Stage 2):** done — mini-GOP pre-submission (deterministic; fixed a P4 non-determinism from timing-dependent fallbacks), in-flight 24 → 64, brain default off at P10+. Result: fast presets went from 4–5% slower to 0.96–1.01x of CPU at P8–P12 (1.17x at park_joy P4), using 1.2–1.5 fewer CPU cores — the pipeline is now latency-starved, and mode decision is the CPU limit. Remaining: GPU ME kernels at ~1.7 ms/frame for ±4×2 / HME windows are ~3x over their arithmetic cost (latency-bound small threadgroups); needs a restructure (multiple SBs per threadgroup, fused HME levels) — required GPU headroom for Stage 3.
- [x] **6.5b GPU ME throughput check:** `benchmarks/bench_svt_me.cpp` shows the production GPU ME already sustains ~0.87 ms/frame (~1,150 fps) at P12 shapes; the encoder-reported 1.66 ms is inflated by overlapping command buffers and GPU clock ramp-down between bursts. Kernel restructure deferred (not the bottleneck). See BENCHMARKS §6.9.
- [x] **6.5 Decoder-match on real data:** guarded capture hooks in SVT (`enc_intra_prediction.c` build_intra_predictors, `full_loop.c` inv-transform recon wrapper; active only with `METALAV1_CAPTURE_DIR`, bitstream md5 unchanged with capture on) record real (input, output) pairs; `tools/replay_capture.cpp` replays them on the Metal kernels. **862k+ real operations across P4/P8 encodes of two clips, 0 mismatches** — all 13 intra modes (incl. edge filter / upsample combos SVT executed) and all 19 transform sizes. SVT's reconstructed frames (`-o`) are byte-identical to `dav1d`'s decode of the same streams (CPU and GPU-ME encodes), closing the chain GPU == SVT == conformant decoder. `scripts/verify_decoder_match.sh` (~6 s) runs it as CTest `metalav1_decoder_match`. Scope: pre-loop-filter operations, 8-bit; loop filters (deblock/CDEF/LR) and 10-bit capture are not covered yet.
- [x] **6.5a Upper-bound test for GPU mode decision:** `METALAV1_MD_ORACLE` (diagnostic). A free, cheapest-possible partition/tool decision only buys 1.10x (pedestrian) / 1.32x (park_joy) at P12; the remaining MD cost is block prediction + transform + quantization + reconstruction. "GPU decides, CPU encodes" is therefore capped well below 900 fps; Stage 3 is re-scoped to a GPU-resident encode pass (6.6). See BENCHMARKS §6.8.
- [~] **6.6a GPU intra partition injection (Stage 3a):** plumbing done and dav1d-verified (GPU kernel `gpu_intra_part.metal`, PD0-tree override in `enc_dec_process.c`, submit in `pd_process.c`, `METALAV1_GPU_INTRA_PART`). First decision model loses 5–8% BD-rate vs SVT PD0 at best lambda (BENCHMARKS §6.10). Next: directional modes in the GPU search, a residual-dependent rate proxy, closed-loop neighbours, then skip PD0 to bank the speed.
- [ ] **6.6 GPU intra-frame encoder** (SATD mode/partition decision + fwd txfm/quant + recon, tile × wavefront parallel), SVT entropy coder writes the bitstream; then single-ref inter, then compound + CDEF/LR search.

## Phase 5 — Production Encoder & Ecosystem Integration [PLANNED]

- [ ] Production CLI (`metalav1`) with `--backend={auto,cpu,metal,hybrid}`, hardware telemetry, and preset tuning.
- [ ] Support across Apple Silicon family (M1/M2/M3/M4 Base, Pro, Max, Ultra).
- [ ] Optional VideoToolbox hardware-accelerated source decoding (`CVPixelBuffer` / `IOSurface` -> Metal zero-copy).
- [ ] FFmpeg `libmetalav1` wrapper & HandBrake integration exploration.

---

## Known Bottlenecks & Constraints

0. **Single-process SVT-AV1 fast-preset ceiling (~190–200 fps 1080p on M4):** at P10/P12 only 4.4–7.3 of 10 cores are busy (content dependent); GOP-aligned multi-instance chunking recovers up to 1.82x on long low-motion clips.
1. **Metal Command Buffer Latency (~40–150 µs):** Rules out per-block or per-SB synchronous GPU calls; requires frame-level or multi-frame batching.
2. **Strong ARM NEON + DotProd Baseline:** Apple M4's 4 P-cores + 6 E-cores with `udot` achieve very high single-frame SAD throughput; GPU advantage scales strongly with search area size (`R >= 8`), multi-reference batching, 4K resolution, and 10-bit pixel depth (where NEON lacks `udot`).
3a. **P-core-bound reference chain at P4 (2026-12-07, BENCHMARKS §8):** half of all pictures form a serial chain
   (start → mode decision → loop filters → entropy coding → next picture), mode decision of one picture keeps ~4
   threads busy, and four P cores do two thirds of all instructions. Idle E cores and idle picture slots do not
   translate into fps.
3. **Mode Decision Dominance (62–69%; 75.6% of busy CPU at P4 once exact HME is on, 2026-12-06):** Pure open-loop ME offload alone cannot hit 2–3x end-to-end speedup; Phase 3–4 multi-stage offload + MD guidance is essential.
4. **Toolchain Pitfall on macOS:** If Nix/Homebrew GCC appears ahead of `/usr/bin/clang` on `PATH`, CMake picks GCC, which cannot compile Objective-C++ Metal frameworks (`-fobjc-arc`, `<Metal/Metal.h>`). Always configure MetalAV1 with `/usr/bin/clang` and `/usr/bin/clang++`.

---

## Rejected Approaches

- **Blocking on GPU results in exact offloads:** ME threads waiting for a mini-GOP's GPU batch serialized SVT's
  parallel ME burst (32 pictures queued at once): 3.6 s of waits per 375 frames, no speedup. Fixed by letting the CPU
  compute any result the GPU has not finished — safe only because the GPU result is bit-identical (2026-12-06).
- **Exact GPU CDEF strength search as a default (2026-12-06):** bit-identical (verify mode: 12,887 filter blocks, 0
  mismatches; encodes identical at P2–P10) but 0.95–0.97x end to end at P4/P6 (BENCHMARKS §7.4). Root cause: the search
  runs between deblocking and the reference frame becoming final, so it is on the critical path of every frame that
  references it. SVT's CPU search is spread over the CDEF segment threads (~0.7 ms latency per frame); the GPU round
  trip is 1.2 ms at best and 2–5 ms inside the encoder (shared GPU, low clocks between bursts). A non-blocking variant
  never had results in time. Kept opt-in (`METALAV1_CDEF_EXACT=1`) as a verified building block. Lesson: offload
  lookahead-side work (ME, TF, TPL) or work that overlaps the encode, not the post-MD filter chain
  (deblock → CDEF → restoration), unless the reference chain is restructured.
- **Critical-path-aware thread QoS (2026-12-07, BENCHMARKS §8.3):** raising a worker to user-interactive while it
  works on a reference picture (mode decision, loop filters, entropy coding) and lowering it to utility / default
  otherwise: ≤ 2%, inside the noise. Background QoS for non-reference work: 8–20% slower (throttled, P cores idle).
  macOS 27 runs every QoS class on free P cores; the class only shifts the shares under contention by ~10 points.
- **Capping the wavefront of reference pictures at the number of P cores (2026-12-07):** 4 / 5 / 6 rows in work,
  with the QoS scheme above. The P-core share of their mode decision rose from 0.72 to 0.85–0.88, the wall time did
  not change (35–40 ms at layers 3/4): the picture needs ~125 ms of P-core work either way.
- **More pictures in flight at P4 (`--lp 5`, `--lp 6`):** identical bitstream, 0–3% slower.
- **Exact GPU HME as a default at P6–P7 (2026-12-08):** with the inheritance gate, −4 to −6% on low-bitrate clips
  and ±1–3% elsewhere (BENCHMARKS §10.2). Stays on at P≤5 only; `METALAV1_HME_MAX_PRESET` moves it for testing.
- **Entropy-context inheritance off at P4–P5 (2026-12-07/08):** P4 4% slower (BENCHMARKS §8.4), P5 +7% on park_joy
  and −3% on pedestrian. The P cores are the limit there; overlapping more pictures slows each one down.
- **Taking entropy coding off the reference chain *exactly* (not implemented, 2026-12-07; superseded at P8+ by
  7.5, which does it by giving up inheritance):** dependents wait for a
  reference's entropy coding only for its frame-end CDFs, which depend on mode decision output alone (CDEF strengths
  are literals, only the three loop-restoration CDFs depend on the filters), so a context-only pass could publish
  them early. Oracle (start dependents at reconstruction, stale contexts): +5.5% on park_joy, +2% on pedestrian at
  P4 before the cost of the extra pass (BENCHMARKS §8.4). Too little for a second entropy pass in the core loop.
- **Branch-free rewrite of RDOQ's level-0/1 step for Apple Clang (2026-12-07):** cycles within noise of the
  unmodified code; not kept.
- **Large threadgroup tiles for the HME SAD kernel:** 12–20 KB staged tiles ran 2–3x slower than 6–8 KB (one
  threadgroup per GPU core); kept 6 KB tiles with column strips for wide windows.

*(Recorded here whenever a benchmarked hypothesis fails to deliver net speedup or hurts quality.)*
- **Static 20 KiB threadgroup memory + scalar `uchar` `absdiff` in Metal ME (v1):** Limited Apple M4 occupancy and scalarized 8-bit ops (~185 GPix/s, 0.39x–0.51x of 10-core NEON MT). Replaced by dynamic exact-sized `half` SRAM + 4-way horizontal sliding-window FP16 exact-integer ALU (**3.6x faster**, up to 687 GPix/s).
- **Offloading isolated single-pass SAD/SSD batches to Metal:** Bandwidth-bound at 0.5 ops/byte; Apple M4 10-core CPU L2/SLC cache outperforms GPU by 1.7x–3.1x (0.32x–0.59x on GPU). Retain single-pass SAD/SSD on CPU NEON; offload only high-reuse kernels (ME, 85-partition SB64 ME, HME, TPL, restoration).
- **Adding extra `enc_dec` (`ModeDecision`) worker threads on 10-core M4 (`METALAV1_MD_BOOST=2/4`):** Measured slower than `0` across P2/P4/4K P6 because SVT-AV1's existing pools already oversubscribe 10 cores and extra threads degrade L2 cache locality. Defaulted to `0` (still overrideable via env var for M4 Pro/Max).
- **Skipping HME L1 at Preset 6+ / aggressive `best_init_sad < 6144` half-window shrink:** Increased bitrate by `+5–6%` on partially-static moving patterns (`testsrc2`). Reverted to full HME L0 + L1 + conservative static exit (`< 512`).
- **Apple M4 SME2 for Mode Decision 2D Transforms / Quantization / Warp:** Rejected after microarchitectural review. M4 has ONE shared SME unit per cluster (only ~4.7x FP32 / ~2x int16 across 4 P-cores, not 19x), `SMSTART/SMSTOP` requires ≥64 FMOPAs to amortize, matmul DCT is O(N²) vs butterfly O(N log N), and AV1 inverse transforms are normative. SME2 is retained *only* for Wiener `compute_stats` (`H += x · xᵀ` Gram matrix).
- **VideoToolbox HEVC Encoder for MV/CU Reuse & Texture-Sampler Subpel Interpolation:** Rejected. HEVC-to-AV1 partition reuse causes 4.9–16.8% BD-rate loss and is superseded by macOS 26+ `VTMotionEstimationSession`; GPU texture samplers only do low-precision bilinear filtering, incompatible with AV1 8-tap 1/16-pel filters.
- **Metal 4 MPP `matmul2d` on M4:** M4 has no dedicated GPU matrix silicon (MPP runs on normal shader cores; GPU Neural Accelerators are M5-only). Reserved for M5+ neural priors.
- **Default-ON Concurrent `VTMotionEstimationSession` + Metal ME on Base M4:** Standalone VT ME runs at 749 fps (`1.33 ms`) at 1080p, but running it concurrently with Metal compute shaders inflated Metal kernel time 4.4x (`7.01 ms -> 31.07 ms`) due to shared GPU pipeline contention, making it slower (`59.8` vs `62.8 fps`) and higher bitrate than native Metal HME+ME. Retained as opt-in (`METALAV1_VT_ME=1`) for CPU-only/standalone pre-analysis or M4 Pro/Max testing.
- **Dense 49×49 Apple M4 SME2 (`SMOPA`) Wiener `compute_stats` (`tools/bench_sme2_wiener.c`):** Verified 100% bit-exact on M4 (`SME_I16I32=1`, `SVL=64 B`), but measured **0.17x** (`1.265 ms` vs SVT-AV1 NEON's `0.213 ms/RU`) because upstream `compute_stats_win7_neon` already exploits 2D Toeplitz shift-invariance (~25x less arithmetic) while SME2 outer-product requires dense patch packing.
- **Blind `--enable-tf 2` Quality-Buying on Sharp Natural Video:** Oracle test on real 375f Xiph 1080p P6 worsened PSNR BD-rate from `+13.52%` to `+15.99%` (`+2.47%` regression). Open-loop TF must stay content-adaptive, not globally cranked.
- **Chunked multi-instance VOD on short / high-motion clips (`park_joy` 250f):** P12 2×lp5 gave +1% fps (192 -> 194) for +0.6% BD-rate; P4/P10 chunking was *slower* than one process because SVT already keeps ~7.5–8.5 cores busy and each chunk adds a keyframe + pipeline fill. Retained only for long content where fast presets leave cores idle (`pedestrian`: 1.82x at P10). An earlier single-run 1.54x smoke result was noise and is withdrawn.
- **MetalAV1 GPU ME at P8:** 101.5 vs 104.9 fps and +0.6% BD-rate vs stock P8 on `park_joy` (parity on `pedestrian`). CPU ME is already cheap at P8; GPU ME stays default only at slow presets.
- **Standalone GPU inverse transform + recon offload:** bit-exact but 0.12x–0.85x of 10-thread SVT NEON wall time per 1080p plane (kernel alone 0.46–1.34 ms vs 0.23–1.07 ms on 10 cores), dominated by 64-bit butterfly math, register spills at 64-point sizes, and sync overhead. Keep CPU NEON for recon inside SVT; GPU recon is only useful inside a GPU-resident pipeline (Phase 6.6). *Update after 6.3:* back-to-back wall time is now 0.29x–1.34x of 10-thread NEON (8-bit mixed 0.84x); still not a standalone win, because the ~0.22 ms per-submission sync is the same size as the work.
- **Chunked multi-instance VOD once input IO is fixed:** with buffered input a single process already keeps ~7.8/10 cores busy; 2×lp5 chunking is 11–17% *slower* than one process at P10/P12 (pedestrian ×3: 351 vs 397 fps at P10). The earlier 1.82x VOD win was an artifact of the mmap main-thread stall.
- **PGO retrained on P2–P12 (Stage 1):** −2% to +1% vs the P2–P6 profile, byte-identical output; no gain. `scripts/build_pgo.sh` now trains P2–P12 anyway and always rebuilds the PGO-use stage clean (stale objects with a different profile made ThinLTO fail with conflicting `ProfileSummary`).
- **`--lp 5/6` and per-stage QoS at fast presets (Stage 1):** all within ±5–10% noise, no consistent direction across clips; SVT's default lp 4 kept.
- **SB64 ME without a staged reference tile (to raise occupancy):** ~2x slower (P10 GPU ME 1.67 → 3.04 ms/frame; P4 7.7 → 14.3 ms) — vectorized threadgroup reads beat the extra occupancy. Reverted.
- **2-row vertical register blocking in `svt_sad_loop.metal` (2026-12-08):** verified bit-exact (82,158/82,158 searches), but extra `float4`/`half4` accumulators reduced Apple M4 GPU occupancy and regressed exact HME GPU time from `5.44 → 7.60 ms/frame`. Reverted.
- **Exact GPU HME stage-2 (L1) on by default on base M4 (2026-12-08):** ~95% of L1 jobs arrived after ME reached the block (`975,882 / 1,023,984 gpu not ready`) while burning +6 ms GPU and +1.5 ms CPU/frame (−4.5% at P4). Defaulted off for encoder runs (`METALAV1_HME_L1=1` opt-in).
- **Partial CDF inheritance by temporal layer at P8 (2026-12-08):** inheriting on Layer 0 (`+2.56%` BD), Layers 0–1 (`+2.32%`), or all layers except top ref/leaf (`+2.04%`) did not fix `snow_mnt`'s `+2.76%` BD-rate loss because every frame in a static grainy sequence benefits from adapted CDFs. Replaced by the mini-GOP TPL EOB gate (`+2.76% → +0.71%`).
- **4-round batched `tg_half64` in `svt_open_loop_me.metal` (2026-12-08):** extra TG SRAM + register arrays slightly reduced GPU occupancy (`0.996` vs `0.981 ms/frame`). Kept simpler 2-slot double-buffered `tg_half64` + fused single-pass `zz_sad/hme_sad/max_s8`.

