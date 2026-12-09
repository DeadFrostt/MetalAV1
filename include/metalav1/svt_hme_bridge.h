#ifndef METALAV1_SVT_HME_BRIDGE_H
#define METALAV1_SVT_HME_BRIDGE_H

// Exact GPU HME (Phase 7.2b): SVT-AV1's pre-HME, HME level-0 and HME level-1 window searches
// computed on the GPU, bit-exact with svt_sad_loop_kernel().
//
// Stage 1: the picture-decision hook enumerates, per picture, every pre-HME / level-0 window search
// SVT-AV1's ME will make (same source/reference pointers, strides and window sizes) and submits
// them as one GPU batch.
// Stage 2 (optional): level-1 windows are centred on level-0 results, so they cannot be enumerated
// up front. Once stage 1 has completed, the runtime calls the picture's planner on its own worker
// thread. The planner replays SVT's pre-HME / level-0 logic against the stage-1 results and returns
// the level-1 window searches, which the runtime submits as a second batch.
// When ME runs, each svt_sad_loop_kernel() call site looks its call up by its exact arguments; a
// match returns the GPU result, anything else (a miss, a window not predicted, a batch not finished)
// runs the CPU kernel. SVT-AV1's control flow is untouched, so the encode is identical to a CPU-only
// encode whatever the GPU timing.

#include <stdint.h>

#include "metalav1/svt_me_bridge.h"

#ifdef __cplusplus
extern "C" {
#endif

// Reference samples the GPU kernel stages per chunk (kTileBytes / 2 in svt_sad_loop.metal). A job whose
// (window width + block width) x (block reach) does not fit runs on the CPU.
#define METALAV1_HME_TILE_SAMPLES 3072u

#define METALAV1_HME_MAX_PLANES 9  // source + METALAV1_SVT_MAX_TOTAL_REFS references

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

// A planner's output: the next stage's window searches and the planes they point into.
typedef struct MetalAv1HmeStage {
    MetalAv1PlaneDesc   planes[METALAV1_HME_MAX_PLANES];
    uint32_t            num_planes;
    MetalAv1SadLoopJob* jobs;  // malloc()ed by the planner, free()d by the runtime
    uint32_t            num_jobs;
} MetalAv1HmeStage;

// Stage-2 planner. Runs on a runtime worker thread after the picture's stage-1 batch completed, at most
// once, and never after metalav1_hme_release() of the picture has returned (release waits for a
// planner that is running). It should poll *cancel (set by release) and return early when it is
// non-zero. Returns 1 if `out` holds jobs to submit.
typedef int (*MetalAv1HmePlanFn)(void* ctx, uint64_t picture_number, const volatile int* cancel,
                                 MetalAv1HmeStage* out);
// Frees the planner context; called exactly once per submitted planner (also if it never ran).
typedef void (*MetalAv1HmePlanFree)(void* ctx);

// Submits all stage-1 window searches of one picture. `planes` lists every SVT plane the jobs point
// into (padded; y_buffer points at sample (0,0)). `plan` (may be NULL) is the stage-2 planner; when
// the call returns 0 the runtime has already called plan_free(plan_ctx). Returns 1 if queued.
int metalav1_hme_submit(uint64_t picture_number, uint32_t num_sbs, const MetalAv1PlaneDesc* planes,
                        uint32_t num_planes, const MetalAv1SadLoopJob* jobs, uint32_t num_jobs,
                        MetalAv1HmePlanFn plan, MetalAv1HmePlanFree plan_free, void* plan_ctx);

// Deferred stage 1 (METALAV1_HME_ASYNC=1): the picture-decision hook only snapshots its inputs; the
// enumeration runs on the runtime's worker thread, off SVT's serial picture-decision thread. Same
// lifetime rules as the planner (runs at most once, never after release() returned, polls *cancel).
// Fills `out` with the stage-1 jobs (malloc()ed; freed by the runtime) and the number of 64x64 blocks,
// and may hand back a stage-2 planner. Returns 1 if `out` holds jobs.
typedef int (*MetalAv1HmeEnumFn)(void* ctx, uint64_t picture_number, const volatile int* cancel,
                                 MetalAv1HmeStage* out, uint32_t* num_sbs, MetalAv1HmePlanFn* plan,
                                 MetalAv1HmePlanFree* plan_free, void** plan_ctx);

// 1 if METALAV1_HME_ASYNC=1 (opt-in until measured on device).
int metalav1_hme_deferred_enabled(void);

// Registers the picture and queues `enumerate` on the worker thread; `free_ctx(ctx)` is called exactly
// once. Returns 1 if queued (or the picture was already submitted).
int metalav1_hme_submit_deferred(uint64_t picture_number, MetalAv1HmeEnumFn enumerate, MetalAv1HmePlanFree free_ctx,
                                 void* ctx);

// Looks up one call (all key fields must match). On a hit writes SVT's outputs (best SAD and the
// position within the window) and returns 1; returns 0 if the CPU kernel must run.
int metalav1_hme_lookup(uint64_t picture_number, const MetalAv1SadLoopJob* key, uint64_t* best_sad,
                        int16_t* x_search_center, int16_t* y_search_center);

// Frees a picture's results once all of its 64x64 blocks finished ME. Cancels a pending planner and
// waits for a running one.
void metalav1_hme_release(uint64_t picture_number);

// 1 on the runtime's planner thread while a planner runs (the SVT side uses it to skip diagnostics).
int metalav1_hme_in_planner(void);

// Releases every outstanding picture and stops the planner thread (encoder teardown).
void metalav1_hme_shutdown(void);

// Debug/verification counters (also printed at exit with METALAV1_STATS=1).
void metalav1_hme_count_verify(int mismatch);

#ifdef __cplusplus
}
#endif

#endif  // METALAV1_SVT_HME_BRIDGE_H
