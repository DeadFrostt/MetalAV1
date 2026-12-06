# MetalAV1 Architecture

## 1. Design Principles

1. **Heterogeneous Overlap First:** The CPU (ARM NEON/DotProd/I8MM) and GPU (Metal compute) must work concurrently on different frames and stages — never stall the CPU pipeline waiting on fine-grained GPU calls.
2. **Zero-Copy Unified Memory:** Allocate persistent, page-aligned `MTLResourceStorageModeShared` buffer pools so SVT-AV1 picture planes and Metal kernels share physical RAM without staging copies.
3. **Batched, Frame-Level Dispatch:** Amortize Metal command-buffer latency (~40–150 µs) by processing all blocks in a frame (or multi-reference batch) per compute dispatch.
4. **Minimal Upstream Delta:** Keep `third_party/SVT-AV1/` pristine; route all Metal integration through thin C-ABI hooks under `src/encoder/` with automatic CPU fallback.
5. **Measured Placement Only:** Workload placement (CPU vs. GPU vs. Hybrid) is governed by empirical benchmarks on Apple Silicon (`MetalBackend` + `WorkloadScheduler`).

---

## 2. Layered System Architecture

```text
+-----------------------------------------------------------------------+
|                       CLI / Encoder Frontend                          |
|  (SVT-AV1 API / metalav1 CLI / FFmpeg & HandBrake integration later)  |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
|                   Encoder Integration Layer (src/encoder/)            |
|  - Thin C-ABI hooks into SVT-AV1 (me_process, tpl, cdef, rest)        |
|  - CPU/NEON/DotProd reference & fallback kernels                      |
|  - Runtime backend selection (--backend=auto|cpu|metal|hybrid)        |
+-------------------+-------------------------------+-------------------+
                    |                               |
+-------------------v-----------+   +---------------v-------------------+
|  Adaptive Workload Scheduler  |   |     SVT-AV1 CPU Pipeline          |
|  (src/backend/scheduler.cpp)  |   |  - Mode Decision / RDO (NEON)     |
|  - Resolution/preset/batch    |   |  - Rate Control & Picture Mgmt    |
|    cost model                 |   |  - Entropy Coding & Bitstream     |
|  - Multi-frame in-flight ring |   |  - Reference Picture Buffer       |
|  - Backpressure control       |   +-----------------------------------+
+-------------------+-----------+
                    |
+-------------------v---------------------------------------------------+
|                Metal Compute Runtime (src/backend/)                   |
|  - metal_backend.mm  : MTLDevice, MTLLibrary (.metallib), PSO cache   |
|  - memory_manager.mm : Persistent unified-memory buffer pool (Shared) |
|  - command_queue.mm  : Async MTLCommandQueue, MTLSharedEvent, timing  |
+-------------------+---------------------------------------------------+
                    |
+-------------------v---------------------------------------------------+
|               Metal Compute Shaders (src/metal/)                      |
|  - sad.metal                 : Batched 8-bit & 10-bit SAD / SSD       |
|  - motion_estimation.metal   : Batched full-pel block matching &      |
|                                SVT-style 64x64->8x8 hierarchical SAD  |
|  - hierarchical_search.metal : 2-level coarse-to-fine HME + ME        |
|  - [Phase 4] temporal_filter.metal, transforms.metal, restoration     |
+-----------------------------------------------------------------------+
```

---

## 3. Memory & Synchronization Model (Apple Silicon Unified Memory)

- **Buffer Storage Modes:**
  - Frame inputs & MV/SAD output tables: `MTLResourceStorageModeShared` (CPU writes input YUV / reads compact MV tables directly; GPU reads/writes with zero copy).
  - Intermediate GPU-only scratch (e.g., downsampled HME pyramids, per-candidate SAD volumes): `MTLResourceStorageModePrivate` (stay in GPU cache / memory compression format, zero CPU page-table overhead).
- **Persistent Ring Buffer Pool (`MemoryManager`):**
  - Pre-allocates reusable `BufferSlot` descriptors keyed by capacity bucket and storage mode.
  - Eliminates per-frame `newBufferWithLength` / VM allocation churn during steady-state encoding.
  - Supports zero-copy wrapping of page-aligned existing host buffers via `newBufferWithBytesNoCopy` when alignment matches `vm_page_size` (16 KiB on Apple Silicon).
- **Asynchronous Execution (`CommandQueue`):**
  - Supports both synchronous submission (with exact GPU kernel timestamps via `GPUStartTime` / `GPUEndTime`) and asynchronous ring-buffered submission returning a lightweight `SubmissionHandle` backed by `MTLSharedEvent` / completion callbacks.
  - Up to `K` (default 3–4) frames in flight concurrently to keep all 10+ Apple GPU cores saturated while CPU threads run `ModeDecision` on earlier frames.

---

## 4. Phase 1 Compute Kernel Designs

All kernels support both **8-bit (`uint8_t`)** and **10-bit (`uint16_t`, values 0..1023)** luma buffers with arbitrary row strides and exact boundary clamping.

### 4.1 Batched SAD & SSD (`src/metal/sad.metal`)
- **Workloads:** Batched block pairs `(src_x, src_y)` vs `(ref_x, ref_y)` across block sizes `8x8`, `16x16`, `32x32`, `64x64`.
- **Mapping:** One SIMD-group (32 threads) per block pair (or 1 threadgroup of multiple SIMD-groups for `32x32` / `64x64`), using vectorized `uchar4` / `ushort4` loads, `absdiff()`, and warp-level `simd_sum()` reduction.
- **Precision:** 32-bit unsigned accumulation for SAD (max 64x64x1023 = 4.19M < 2^32); 64-bit unsigned (`uint64_t`) accumulation for 10-bit SSD (max 64x64x1023^2 = 4.29B > 2^32) and 32-bit/64-bit for 8-bit SSD.

### 4.2 Batched Integer-Pel Motion Estimation (`src/metal/motion_estimation.metal`)
1. **Per-Block Exhaustive Full-Pel Search (`me_full_search_{u8,u16}`):**
   - Evaluates a `(2R+1) x (2R+1)` search window around an initial search center `(cx, cy)` for every block in a frame simultaneously.
   - **Threadgroup Cooperative Design:** One threadgroup per source block; loads the source block once into fast threadgroup memory (`<= 4 KiB` for `64x64` u8 or tiled for `u16`), then each thread / SIMD-group evaluates distinct candidate `(dx, dy)` positions (or cooperates across rows) and performs a deterministic tie-breaking argmin reduction (lowest SAD; deterministic tie-break on smallest `dy`, then smallest `dx`).
2. **SVT-AV1 Open-Loop 64x64 Multi-Partition Search (`me_sb64_multip_u8`):**
   - Directly mirrors SVT-AV1's `open_loop_me_fullpel_search_sblock`: for each 64x64 superblock and search candidate `(dx, dy)`, computes all **64 `8x8` SADs**, hierarchically sums them into **16 `16x16`**, **4 `32x32`**, and **1 `64x64`** SADs, and outputs the best `(mvx, mvy, sad)` for all **85 partitions** in a single pass!
   - Eliminates redundant reference fetches compared to searching each block size separately.

### 4.3 Two-Level Hierarchical Motion Estimation (`src/metal/hierarchical_search.metal`)
- **Stage 0 (Downsample):** GPU 2x2 box-filter downsampling (`src` and `ref` -> 1/2 resolution, and optionally 1/4 resolution) in a single coalesced pass.
- **Stage 1 (Coarse Search):** Wide-range search on half/quarter-res pyramid (e.g., `±32` full-pel equivalent = `±16` half-pel or `±8` quarter-pel) with 1 threadgroup per coarse block.
- **Stage 2 (Fine Refinement):** Narrow-range full-resolution refinement (e.g., `±4` or `±8` full-pel) centered on the coarse MV * 2 (or * 4), plus `(0, 0)` zero-MV candidate check — matching SVT-AV1's HME -> Search Center Selection -> Full-Pel ME structure.

---

## 5. Adaptive Workload Scheduling (`src/backend/scheduler.cpp`)

Metal compute has fixed submission overhead (~50–120 µs) and high throughput scaling with total candidate-pixels (`num_blocks * search_candidates * block_area`). Small workloads (e.g., single-block SAD, tiny search windows on low-res frames) run faster on ARM NEON+DotProd.

`WorkloadScheduler` evaluates:
- Total pixel-comparisons (`ops = num_blocks * num_candidates * block_w * block_h`)
- Bit depth (`8-bit` vs `10-bit`, since 10-bit lacks `udot` acceleration on NEON)
- Runtime GPU availability and in-flight queue depth
- Explicit user override (`BackendMode::Auto | CpuNeon | Metal | Hybrid`)

Below the empirically calibrated crossover threshold, work stays on NEON; above it, work dispatches asynchronously to Metal (or splits across GPU + CPU in `Hybrid` mode).

---

## 6. Planned SVT-AV1 Integration (Phases 2–4)

- **Phase 2 (ME Integration):** Insert an optional frame-level GPU pre-pass triggered when `PictureDecisionProcess` emits a frame for ME. Store GPU-computed HME search centers and per-SB 85-partition MVs/SADs in an extension struct attached to `PictureParentControlSet`; `svt_aom_motion_estimation_kernel_iter` reads the precomputed MVs when ready, or seamlessly falls back to CPU NEON if disabled or under backpressure.
- **Phase 3 (Async Hybrid Pipeline):** Ring buffer of 4 in-flight frames on GPU running ME/HME for frame `N+3` while CPU `ModeDecision` encodes frame `N`.
- **Phase 4 (Additional Offloads):** Profile-driven expansion into `TASK_TFME` (temporal filtering), `tpl_disp_kernel` (TPL), `cdef_kernel`, and `rest_kernel` (Wiener/SGR search) — targeting the full **30–36%** non-MD CPU budget plus GPU-informed MD candidate pruning.

---

## GPU-Resident Fast Lane (Phase 6) — Design Notes

- **Why:** the frontier sweep (`docs/BENCHMARKS.md` §6) shows offload-into-SVT is Amdahl-capped (~1.1–1.2x at P4, nothing at P8), while single-process SVT-AV1 tops out near 190–200 fps 1080p. Beating that by 2.5–3x needs mode decision + reconstruction on the GPU, with the CPU only running SVT-AV1's entropy coder / rate control per tile and frame.
- **Normative-code reuse instead of hand ports:** the AV1 inverse transform must match every decoder bit for bit. `tools/gen_metal_inv_txfm.py` rewrites upstream `inv_transforms.c` 1-D transforms into `src/metal/av1_inv_txfm_1d.h`, which compiles both as MSL and as C++ (address-space macros `MAV1_THREAD` / `MAV1_CONSTANT`). Re-run it after rebasing SVT-AV1.
- **Verification ladder:** (1) kernel vs SVT normative C (any input) and vs the SIMD kernels SVT ships, i.e. dav1d's transform (conformant ranges only); (2) replay of real SVT decisions vs `dav1d` decoded frames; (3) full GPU-decided bitstreams decoded by `dav1d` + BD-rate on the frontier harness.
- **Parallelism plan:** a 1080p SB64 wavefront exposes only ~15 SBs at a time, so GPU occupancy comes from AV1 tiles × same-temporal-layer frames × wavefront.
- **Test reference shim:** `src/encoder/svt_recon_ref.c` is compiled against SVT internal headers so struct/enum layouts always match; on Apple Silicon SVT's RTCD table has no C fallback (`CONFIG_ARM_NEON_IS_GUARANTEED`), so the C reference calls the per-size `*_c` functions directly.
