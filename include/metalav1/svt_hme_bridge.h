#ifndef METALAV1_SVT_HME_BRIDGE_H
#define METALAV1_SVT_HME_BRIDGE_H

// Exact GPU HME (Phase 7.2b): SVT-AV1's pre-HME and HME level-0 window searches computed on the
// GPU, bit-exact with svt_sad_loop_kernel().
//
// The picture-decision hook enumerates, per picture, every window search SVT-AV1's ME will make
// (same source/reference pointers, strides and window sizes) and submits them as one GPU batch.
// When ME runs, sixteenth_sad_loop() looks each call up by its exact arguments; a match returns
// the GPU result, anything else (a miss, a window the enumeration did not predict) runs the CPU
// kernel. SVT-AV1's control flow is untouched, so the encode is identical to a CPU-only encode.

#include <stdint.h>

#include "metalav1/svt_me_bridge.h"

#ifdef __cplusplus
extern "C" {
#endif

// Reference samples the GPU kernel stages per chunk (kTileBytes / 2 in svt_sad_loop.metal). A job whose
// (window width + block width) x (block reach) does not fit runs on the CPU.
#define METALAV1_HME_TILE_SAMPLES 3072u

// One svt_sad_loop_kernel() call. The pointer/stride/size fields are the lookup key.
typedef struct MetalAv1SadLoopJob {
    const uint8_t* src;             // source block top-left
    const uint8_t* ref;             // search window top-left
    uint32_t       src_stride;      // as passed (already doubled for sub-sampled SAD)
    uint32_t       ref_stride;      // as passed (already doubled for sub-sampled SAD)
    uint32_t       src_stride_raw;  // reference row step between search rows
    uint16_t       block_w;
    uint16_t       block_h;         // rows actually summed
    int16_t        sa_w;
    int16_t        sa_h;
    uint8_t        skip_search_line;
    uint32_t       sb_index;        // 64x64 block the call belongs to
} MetalAv1SadLoopJob;

// 1 if exact GPU HME is on: METALAV1_GPU != 0, Metal is available, and either METALAV1_ME_EXACT=1 or
// (unset and) the preset default applies (enc_mode <= 5). METALAV1_ME_EXACT=0 selects the legacy
// approximate GPU ME instead. While exact HME is on, the GPU lookahead brain is off.
int metalav1_hme_exact_enabled(void);

// Called once at encoder init with the SVT preset (from metalav1_svt_configure()).
void metalav1_hme_configure(int enc_mode);

// Submits all window searches of one picture. `planes` lists every SVT plane the jobs point into
// (padded; y_buffer points at sample (0,0)). Returns 1 if queued on the GPU.
int metalav1_hme_submit(uint64_t picture_number, uint32_t num_sbs, const MetalAv1PlaneDesc* planes,
                        uint32_t num_planes, const MetalAv1SadLoopJob* jobs, uint32_t num_jobs);

// Looks up one call (all key fields must match). On a hit writes SVT's outputs (best SAD and the
// position within the window) and returns 1; returns 0 if the CPU kernel must run.
int metalav1_hme_lookup(uint64_t picture_number, const MetalAv1SadLoopJob* key, uint64_t* best_sad,
                        int16_t* x_search_center, int16_t* y_search_center);

// Frees a picture's results once all of its 64x64 blocks finished ME.
void metalav1_hme_release(uint64_t picture_number);

// Debug/verification counters (also printed at exit with METALAV1_STATS=1).
void metalav1_hme_count_verify(int mismatch);

#ifdef __cplusplus
}
#endif

#endif  // METALAV1_SVT_HME_BRIDGE_H
