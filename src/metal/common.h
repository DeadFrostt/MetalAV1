#pragma once

#include <metal_stdlib>
using namespace metal;

struct BlockPairDesc {
    uint src_x;
    uint src_y;
    uint ref_x;
    uint ref_y;
};

struct SearchBlockDesc {
    uint  src_x;
    uint  src_y;
    short center_x;
    short center_y;
    uint  reserved;
};

struct MotionVectorResult {
    short mvx;
    short mvy;
    uint  sad;
};

struct SadParams {
    uint src_stride;
    uint ref_stride;
    uint num_pairs;
    uint block_size;
};

struct MeParams {
    uint width;
    uint height;
    uint src_stride;
    uint ref_stride;
    uint num_blocks;
    uint block_size;
    int  search_rx;
    int  search_ry;
    uint tile_stride;   // 4-element-aligned ref tile row pitch in threadgroup memory (0 = device fallback)
    uint use_tg_ref;    // 1 if ref tile fits in dynamic threadgroup memory, else 0
};

struct DownsampleParams {
    uint src_width;
    uint src_height;
    uint src_stride;
    uint dst_width;
    uint dst_height;
    uint dst_stride;
};

struct HmeFineParams {
    uint width;
    uint height;
    uint src_stride;
    uint ref_stride;
    uint blocks_x;
    uint blocks_y;
    uint block_size;
    int  fine_rx;
    int  fine_ry;
    uint tile_stride;
    uint use_tg_ref;
};

// Deterministic comparison: lower SAD wins; on tie, lower candidate index (row-major dy, then dx) wins.
inline bool is_better_mv(uint sad_new, uint idx_new, uint sad_cur, uint idx_cur) {
    return (sad_new < sad_cur) || (sad_new == sad_cur && idx_new < idx_cur);
}
