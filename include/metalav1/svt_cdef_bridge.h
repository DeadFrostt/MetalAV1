// MetalAV1 exact GPU CDEF strength search.
//
// SVT-AV1's CDEF search (cdef_process.c: cdef_seg_search) filters every non-skip 8x8 unit of every
// 64x64 filter block with each candidate strength and measures the SSE against the source. All of
// that is a pure function of the post-deblocking recon, the source and the per-block skip list, so
// the DLF kernel submits the whole frame to the GPU once its recon is final; the CDEF segment
// threads then read the per-(filter block, plane, strength) SSE, direction and variance back.
// The GPU reproduces svt_cdef_filter_block_8bit[_bounded] + svt_aom_compute_cdef_dist_8bit and
// svt_aom_cdef_find_dir exactly (integer math), so the bitstream is identical to the CPU search;
// any frame the GPU path does not cover is searched on the CPU as before.
//
// Opt-in (METALAV1_CDEF_EXACT=1): on an M4 it is bit-identical but 3-5% slower end to end, because
// the search is on the reference-frame critical path (deblock -> CDEF -> restoration -> reference
// ready) and the GPU round trip is longer than SVT's parallel CPU search. Kept as a verified
// building block for a pipeline that moves this work off the critical path.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define METALAV1_CDEF_MAX_STRENGTHS 64

typedef struct MetalAv1CdefFrame {
    uint64_t        picture_number;
    const uint8_t*  rec[3];             // post-deblocking recon, frame origin (8-bit)
    uint32_t        rec_stride[3];
    const uint8_t*  src[3];             // source the search measures against, frame origin
    uint32_t        src_stride[3];
    uint32_t        mi_rows, mi_cols;   // 4x4 units; both must be even (8x8-aligned frame)
    uint32_t        nvfb, nhfb;         // 64x64 filter blocks
    const uint64_t* fb_mask;            // [nvfb * nhfb]: bit (by * 8 + bx) set for each listed 8x8 unit
    uint32_t        num_strengths;      // first-pass + second-pass candidates
    uint8_t         strength[METALAV1_CDEF_MAX_STRENGTHS];
    uint8_t         uv_enabled[METALAV1_CDEF_MAX_STRENGTHS];
    int32_t         damping;            // 3 + (base_q_idx >> 6); the kernel applies the chroma -1
    uint32_t        luma_sub;           // row sub-sampling of the 8x8 luma search (1, 2 or 4)
} MetalAv1CdefFrame;

// Results for one 64x64 filter block, valid until metalav1_cdef_release().
typedef struct MetalAv1CdefFb {
    const uint32_t* sse;  // [3][num_strengths]: SSE of the filtered rows that the CPU would measure
    const uint8_t*  dir;  // [64] direction per 8x8 unit (by * 8 + bx), listed units only
    const int32_t*  var;  // [64] directional variance (>> 10), listed units only
} MetalAv1CdefFb;

int  metalav1_cdef_exact_enabled(void);
// Copies what the GPU needs and dispatches; returns 1 if the frame was submitted.
int  metalav1_cdef_submit(const MetalAv1CdefFrame* frame);
// Blocks until the frame's GPU work is done; returns 1 and fills *out on success, 0 to make the
// caller search on the CPU.
int  metalav1_cdef_fetch(uint64_t picture_number, uint32_t fb_index, MetalAv1CdefFb* out);
void metalav1_cdef_release(uint64_t picture_number);
void metalav1_cdef_count_verify(int mismatch);

#ifdef __cplusplus
}
#endif
