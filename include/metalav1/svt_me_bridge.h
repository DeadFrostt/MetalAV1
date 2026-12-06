#ifndef METALAV1_SVT_ME_BRIDGE_H
#define METALAV1_SVT_ME_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define METALAV1_SVT_MAX_LISTS 2
#define METALAV1_SVT_MAX_REFS_PER_LIST 4
#define METALAV1_SVT_MAX_TOTAL_REFS 8
#define METALAV1_SVT_SB64_PU_COUNT 85

typedef struct MetalAv1PlaneDesc {
    const uint8_t* y_buffer;  // Points to (0,0); valid pixels exist in [-border .. width + border)
    uint32_t       width;
    uint32_t       height;
    uint32_t       stride;
    uint32_t       border;
} MetalAv1PlaneDesc;

typedef struct MetalAv1RefDesc {
    uint64_t          picture_number;
    MetalAv1PlaneDesc full;
    MetalAv1PlaneDesc quarter;
    MetalAv1PlaneDesc sixteenth;
    int32_t           me_rx;      // Full-pel ME search half-width around HME center
    int32_t           me_ry;      // Full-pel ME search half-height around HME center
    int32_t           hme_l0_rx;  // 1/16-res HME search half-width
    int32_t           hme_l0_ry;  // 1/16-res HME search half-height
    int32_t           hme_l1_rx;  // 1/4-res HME search half-width
    int32_t           hme_l1_ry;  // 1/4-res HME search half-height
    uint8_t           list_index;
    uint8_t           ref_index;
} MetalAv1RefDesc;

typedef struct MetalAv1FrameMeRequest {
    uint64_t          picture_number;
    uint32_t          aligned_width;
    uint32_t          aligned_height;
    uint32_t          sbs_x;
    uint32_t          sbs_y;
    uint8_t           sub_sad;        // 1 = SUB_SAD_SEARCH (every other row, << 1), 0 = FULL_SAD_SEARCH
    uint8_t           enable_hme_l0;
    uint8_t           enable_hme_l1;
    uint8_t           is_ref;
    uint16_t          hme_prune_pct;  // 0 = disabled, else SVT prune_ref_if_hme_sad_dev_bigger_than_th
    uint8_t           enc_mode;       // SVT preset (enc_mode); brain features are skipped at >= 10 by default
    MetalAv1PlaneDesc src_full;
    MetalAv1PlaneDesc src_quarter;
    MetalAv1PlaneDesc src_sixteenth;
    uint32_t          num_refs;
    MetalAv1RefDesc   refs[METALAV1_SVT_MAX_TOTAL_REFS];
} MetalAv1FrameMeRequest;

// Compact per-64x64 SB intelligence features computed on Metal GPU in the same lookahead pass (V2).
typedef struct MetalAv1SbBrain {
    uint16_t sad64_per_px_q4;  // (best_sad_64x64 * 16) / 4096 (SAD/pixel in Q4)
    uint16_t split_gain_64_32; // 0..1000 (tenths of % SAD drop from 64->32)
    uint16_t split_gain_32_16; // 0..1000 (max across 4 quadrants)
    uint16_t split_gain_16_8;  // 0..1000 (max across 16 blocks)
    uint16_t mv_spread_32;     // max L1 MV distance (full-pel) among 32x32 blocks vs 64x64
    uint16_t mv_spread_16;     // max L1 MV distance (full-pel) among 16x16 blocks vs 64x64
    uint16_t sb_var;           // luma variance of 64x64 block
    uint16_t inter_satd_q4;    // 4x4 Hadamard SATD per pixel (Q4) at best GPU MV
    uint16_t intra_satd_q4;    // 4x4 Hadamard SATD per pixel (Q4) for min(DC, H, V) open-loop intra
    uint16_t ref_margin_pct;   // (2nd_best_ref_sad - best_ref_sad) * 100 / best_ref_sad (0 if 1 ref)
    uint8_t  subpel_gain_pct;  // 0..100: % SATD reduction from full-pel -> best half-pel offset
    uint8_t  anisotropy;       // 0..100 directional edge anisotropy (|grad_h - grad_v|/(grad_h+grad_v))
    uint8_t  valid;            // 1 if valid GPU brain data exists for this SB
    uint8_t  pad0;
} MetalAv1SbBrain;

// Returns 1 if Metal GPU ME acceleration is enabled at runtime (METALAV1_GPU != 0) and Metal initialized.
int metalav1_svt_is_enabled(void);

// Called once at encoder init (before any picture) with the SVT preset. Fixes preset-dependent
// defaults deterministically: the GPU Lookahead Brain (all hooks) defaults OFF at enc_mode >= 10,
// where it measured 3-5% slower end to end. METALAV1_BRAIN, if set, always wins.
void metalav1_svt_configure(int enc_mode);

// Returns GPU Lookahead Brain aggressiveness level from METALAV1_BRAIN (0=off, 1=conservative, 2=balanced, 3=fast).
int metalav1_svt_brain_level(void);

// Returns bitmask of enabled GPU Brain hooks from METALAV1_BRAIN_MASK:
//   bit 0 (1):   skip RDOQ during draft PD_PASS_0
//   bit 1 (2):   GPU-guided SB depth pruning
//   bit 2 (4):   GPU-guided NSQ rectangular split pruning
//   bit 3 (8):   GPU-guided PME/TXT pruning
//   bit 4 (16):  GPU-guided trial-RDOQ cutoff on smooth leaf SBs
//   bit 5 (32):  GPU V2 Half-Pel SATD subpel precision cap
//   bit 6 (64):  GPU V2 Ref-Dominance compound/bipred3x3 pruning
//   bit 7 (128): GPU V2 Inter-vs-Intra SATD intra-tool pruning (cfl/filter_intra/inter_intra)
//   bit 8 (256): GPU V2 Coherent-Motion Warp/OBMC pruning
uint32_t metalav1_svt_brain_mask(void);

// Fetches GPU Lookahead Brain features for a superblock at (sb_origin_x, sb_origin_y) of size sb_size (64 or 128).
// For 128x128 SBs, conservatively aggregates (max split gain / spread / variance) across covered 64x64 sub-blocks.
// Returns 1 on hit, 0 if unavailable.
int metalav1_svt_get_sb_brain(uint64_t picture_number, uint32_t sb_origin_x, uint32_t sb_origin_y,
                              uint32_t sb_size, MetalAv1SbBrain* out_brain);

// Returns extra ModeDecision threads recommended when GPU offloads ME (0 when disabled).
uint32_t metalav1_svt_md_thread_boost(void);

// Phase 3 Async Pre-Dispatch: submits an entire frame (all SBs x all refs, HME + 85-partition ME)
// to Metal asynchronously without blocking the caller (called from pd_process.c).
// Returns 1 if submitted to GPU, 0 if caller should let CPU fallback handle this frame.
int metalav1_svt_submit_frame_me_async(const MetalAv1FrameMeRequest* req);

// Phase 2 Consumer: waits once per frame for the async Metal command buffer (if still running),
// then copies the 85 Z-order SADs & packed MVs for sb_index into SVT-AV1's MeContext buffers.
// Returns 1 on hit (caller skips CPU HME + integer ME), 0 if CPU fallback should run.
int metalav1_svt_fetch_sb_me(
    uint64_t       picture_number,
    uint32_t       sb_index,
    uint32_t       num_lists,
    const uint8_t  num_refs[METALAV1_SVT_MAX_LISTS],
    uint32_t       p_sb_best_sad[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST][METALAV1_SVT_SB64_PU_COUNT],
    uint32_t       p_sb_best_mv[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST][METALAV1_SVT_SB64_PU_COUNT],
    uint32_t       zz_sad[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST],
    uint64_t       hme_sad[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST],
    int16_t        hme_sc_x[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST],
    int16_t        hme_sc_y[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST]);

// Releases the GPU frame result slot once all SBs of picture_number have finished ME.
void metalav1_svt_release_frame_me(uint64_t picture_number);

// ---- Stage 3a: GPU intra partition analysis (METALAV1_GPU_INTRA_PART=1) ----
// Returns 1 if GPU intra partition decisions are enabled for intra frames.
int metalav1_svt_intra_part_enabled(void);
// Queues the open-loop intra cost analysis for one intra picture (source luma, padded plane).
int metalav1_svt_submit_intra_part(uint64_t picture_number, const MetalAv1PlaneDesc* src, uint32_t sbs_x,
                                   uint32_t sbs_y);
// Fetches the 85 per-block min SATDs and best AV1 intra modes for a 64x64 SB (waits for the GPU if
// needed). Layout: [0] 64x64, [1..4] 32x32, [5..20] 16x16, [21..84] 8x8 (raster within each level).
int metalav1_svt_get_sb_intra_part(uint64_t picture_number, uint32_t sb_x, uint32_t sb_y,
                                   uint32_t satd[METALAV1_SVT_SB64_PU_COUNT], uint8_t mode[METALAV1_SVT_SB64_PU_COUNT]);
// Releases a picture's intra analysis once mode decision is done with it.
void metalav1_svt_release_intra_part(uint64_t picture_number);

// Clean shutdown & optional stats report (when METALAV1_STATS=1).
void metalav1_svt_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif  // METALAV1_SVT_ME_BRIDGE_H
