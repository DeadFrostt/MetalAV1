#include "common.h"

// ============================================================================
// Batched 8-bit SAD
// Dispatched with 1 threadgroup per block pair? No: packed multi-pair per TG
// for 8x8/16x16/32x32 to maximize Apple GPU SIMD-group utilization.
//
// Mapping:
//   8x8   : 8 threads / pair  (1 row per thread, 4 pairs per 32-lane SIMD-group)
//   16x16 : 16 threads / pair (1 row per thread, 2 pairs per 32-lane SIMD-group)
//   32x32 : 32 threads / pair (1 row per thread, 1 pair  per 32-lane SIMD-group)
//   64x64 : 64 threads / pair (1 row per thread, 2 SIMD-groups per pair)
// ============================================================================

kernel void batch_sad_u8_8x8(
    device const uchar*         src    [[buffer(0)]],
    device const uchar*         ref    [[buffer(1)]],
    device const BlockPairDesc* pairs  [[buffer(2)]],
    device uint*                out    [[buffer(3)]],
    constant SadParams&         params [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint pair_idx = gid >> 3;
    if (pair_idx >= params.num_pairs) return;
    uint row = gid & 7u;

    BlockPairDesc p = pairs[pair_idx];
    device const uchar* s = src + (p.src_y + row) * params.src_stride + p.src_x;
    device const uchar* r = ref + (p.ref_y + row) * params.ref_stride + p.ref_x;

    uint acc = 0;
    #pragma unroll
    for (uint c = 0; c < 8; ++c) {
        acc += uint(absdiff(s[c], r[c]));
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    if (row == 0) {
        out[pair_idx] = acc;
    }
}

kernel void batch_sad_u8_16x16(
    device const uchar*         src    [[buffer(0)]],
    device const uchar*         ref    [[buffer(1)]],
    device const BlockPairDesc* pairs  [[buffer(2)]],
    device uint*                out    [[buffer(3)]],
    constant SadParams&         params [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint pair_idx = gid >> 4;
    if (pair_idx >= params.num_pairs) return;
    uint row = gid & 15u;

    BlockPairDesc p = pairs[pair_idx];
    device const uchar* s = src + (p.src_y + row) * params.src_stride + p.src_x;
    device const uchar* r = ref + (p.ref_y + row) * params.ref_stride + p.ref_x;

    uint acc = 0;
    #pragma unroll
    for (uint c = 0; c < 16; ++c) {
        acc += uint(absdiff(s[c], r[c]));
    }

    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    if (row == 0) {
        out[pair_idx] = acc;
    }
}

kernel void batch_sad_u8_32x32(
    device const uchar*         src    [[buffer(0)]],
    device const uchar*         ref    [[buffer(1)]],
    device const BlockPairDesc* pairs  [[buffer(2)]],
    device uint*                out    [[buffer(3)]],
    constant SadParams&         params [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint pair_idx = gid >> 5;
    if (pair_idx >= params.num_pairs) return;
    uint row = gid & 31u;

    BlockPairDesc p = pairs[pair_idx];
    device const uchar* s = src + (p.src_y + row) * params.src_stride + p.src_x;
    device const uchar* r = ref + (p.ref_y + row) * params.ref_stride + p.ref_x;

    uint acc = 0;
    for (uint c = 0; c < 32; c += 4) {
        acc += uint(absdiff(s[c + 0], r[c + 0])) +
               uint(absdiff(s[c + 1], r[c + 1])) +
               uint(absdiff(s[c + 2], r[c + 2])) +
               uint(absdiff(s[c + 3], r[c + 3]));
    }

    uint total = simd_sum(acc);
    if (row == 0) {
        out[pair_idx] = total;
    }
}

kernel void batch_sad_u8_64x64(
    device const uchar*         src    [[buffer(0)]],
    device const uchar*         ref    [[buffer(1)]],
    device const BlockPairDesc* pairs  [[buffer(2)]],
    device uint*                out    [[buffer(3)]],
    constant SadParams&         params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= params.num_pairs) return;
    threadgroup uint partial[2];

    BlockPairDesc p = pairs[tg_id];
    device const uchar* s = src + (p.src_y + tid) * params.src_stride + p.src_x;
    device const uchar* r = ref + (p.ref_y + tid) * params.ref_stride + p.ref_x;

    uint acc = 0;
    for (uint c = 0; c < 64; c += 4) {
        acc += uint(absdiff(s[c + 0], r[c + 0])) +
               uint(absdiff(s[c + 1], r[c + 1])) +
               uint(absdiff(s[c + 2], r[c + 2])) +
               uint(absdiff(s[c + 3], r[c + 3]));
    }

    uint ssum = simd_sum(acc);
    if (simd_lane == 0) {
        partial[simd_id] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        out[tg_id] = partial[0] + partial[1];
    }
}

// ============================================================================
// Batched 10-bit (uint16_t) SAD
// ============================================================================

kernel void batch_sad_u16_8x8(
    device const ushort*        src    [[buffer(0)]],
    device const ushort*        ref    [[buffer(1)]],
    device const BlockPairDesc* pairs  [[buffer(2)]],
    device uint*                out    [[buffer(3)]],
    constant SadParams&         params [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint pair_idx = gid >> 3;
    if (pair_idx >= params.num_pairs) return;
    uint row = gid & 7u;

    BlockPairDesc p = pairs[pair_idx];
    device const ushort* s = src + (p.src_y + row) * params.src_stride + p.src_x;
    device const ushort* r = ref + (p.ref_y + row) * params.ref_stride + p.ref_x;

    uint acc = 0;
    #pragma unroll
    for (uint c = 0; c < 8; ++c) {
        acc += uint(absdiff(s[c], r[c]));
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    if (row == 0) out[pair_idx] = acc;
}

kernel void batch_sad_u16_16x16(
    device const ushort*        src    [[buffer(0)]],
    device const ushort*        ref    [[buffer(1)]],
    device const BlockPairDesc* pairs  [[buffer(2)]],
    device uint*                out    [[buffer(3)]],
    constant SadParams&         params [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint pair_idx = gid >> 4;
    if (pair_idx >= params.num_pairs) return;
    uint row = gid & 15u;

    BlockPairDesc p = pairs[pair_idx];
    device const ushort* s = src + (p.src_y + row) * params.src_stride + p.src_x;
    device const ushort* r = ref + (p.ref_y + row) * params.ref_stride + p.ref_x;

    uint acc = 0;
    #pragma unroll
    for (uint c = 0; c < 16; ++c) {
        acc += uint(absdiff(s[c], r[c]));
    }

    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    if (row == 0) out[pair_idx] = acc;
}

kernel void batch_sad_u16_32x32(
    device const ushort*        src    [[buffer(0)]],
    device const ushort*        ref    [[buffer(1)]],
    device const BlockPairDesc* pairs  [[buffer(2)]],
    device uint*                out    [[buffer(3)]],
    constant SadParams&         params [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint pair_idx = gid >> 5;
    if (pair_idx >= params.num_pairs) return;
    uint row = gid & 31u;

    BlockPairDesc p = pairs[pair_idx];
    device const ushort* s = src + (p.src_y + row) * params.src_stride + p.src_x;
    device const ushort* r = ref + (p.ref_y + row) * params.ref_stride + p.ref_x;

    uint acc = 0;
    for (uint c = 0; c < 32; c += 4) {
        acc += uint(absdiff(s[c + 0], r[c + 0])) +
               uint(absdiff(s[c + 1], r[c + 1])) +
               uint(absdiff(s[c + 2], r[c + 2])) +
               uint(absdiff(s[c + 3], r[c + 3]));
    }

    uint total = simd_sum(acc);
    if (row == 0) out[pair_idx] = total;
}

kernel void batch_sad_u16_64x64(
    device const ushort*        src    [[buffer(0)]],
    device const ushort*        ref    [[buffer(1)]],
    device const BlockPairDesc* pairs  [[buffer(2)]],
    device uint*                out    [[buffer(3)]],
    constant SadParams&         params [[buffer(4)]],
    uint tg_id     [[threadgroup_position_in_grid]],
    uint tid       [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= params.num_pairs) return;
    threadgroup uint partial[2];

    BlockPairDesc p = pairs[tg_id];
    device const ushort* s = src + (p.src_y + tid) * params.src_stride + p.src_x;
    device const ushort* r = ref + (p.ref_y + tid) * params.ref_stride + p.ref_x;

    uint acc = 0;
    for (uint c = 0; c < 64; c += 4) {
        acc += uint(absdiff(s[c + 0], r[c + 0])) +
               uint(absdiff(s[c + 1], r[c + 1])) +
               uint(absdiff(s[c + 2], r[c + 2])) +
               uint(absdiff(s[c + 3], r[c + 3]));
    }

    uint ssum = simd_sum(acc);
    if (simd_lane == 0) partial[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) out[tg_id] = partial[0] + partial[1];
}

// ============================================================================
// Batched 8-bit SSD (outputs uint64_t)
// ============================================================================

kernel void batch_ssd_u8(
    device const uchar*         src    [[buffer(0)]],
    device const uchar*         ref    [[buffer(1)]],
    device const BlockPairDesc* pairs  [[buffer(2)]],
    device ulong*               out    [[buffer(3)]],
    constant SadParams&         params [[buffer(4)]],
    uint tg_id     [[threadgroup_position_in_grid]],
    uint tid       [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= params.num_pairs) return;
    const uint B = params.block_size;
    // Launched with min(B, 64) threads (32 for 8/16/32, 64 for 64).
    threadgroup ulong partial[2];

    BlockPairDesc p = pairs[tg_id];
    uint acc = 0;
    // Note: max 64*64*255*255 = 266,305,600 < UINT_MAX, so uint32 row/block sum is overflow-free for u8.
    if (tid < B) {
        device const uchar* s = src + (p.src_y + tid) * params.src_stride + p.src_x;
        device const uchar* r = ref + (p.ref_y + tid) * params.ref_stride + p.ref_x;
        for (uint c = 0; c < B; ++c) {
            int d = int(s[c]) - int(r[c]);
            acc += uint(d * d);
        }
    }

    uint ssum = simd_sum(acc);
    if (B <= 32) {
        if (tid == 0) out[tg_id] = ulong(ssum);
    } else {
        if (simd_lane == 0) partial[simd_id] = ulong(ssum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) out[tg_id] = partial[0] + partial[1];
    }
}

// ============================================================================
// Batched 10-bit (uint16_t) SSD (64-bit accumulation prevents overflow at 64x64)
// Max row SSD for 10-bit (64 * 1023^2 = 66,977,856) fits in uint32;
// block sum up to 4,286,582,784 can exceed uint32_max (4,294,967,295 is very close,
// and 12-bit would exceed it), so combine in ulong across rows!
// ============================================================================

kernel void batch_ssd_u16(
    device const ushort*        src    [[buffer(0)]],
    device const ushort*        ref    [[buffer(1)]],
    device const BlockPairDesc* pairs  [[buffer(2)]],
    device ulong*               out    [[buffer(3)]],
    constant SadParams&         params [[buffer(4)]],
    uint tg_id     [[threadgroup_position_in_grid]],
    uint tid       [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= params.num_pairs) return;
    const uint B = params.block_size;
    // Threadgroup holds row sums safely for 64-bit reduction.
    threadgroup ulong row_sums[64];

    BlockPairDesc p = pairs[tg_id];
    ulong acc = 0;
    if (tid < B) {
        device const ushort* s = src + (p.src_y + tid) * params.src_stride + p.src_x;
        device const ushort* r = ref + (p.ref_y + tid) * params.ref_stride + p.ref_x;
        for (uint c = 0; c < B; ++c) {
            long d = long(s[c]) - long(r[c]);
            acc += ulong(d * d);
        }
    }

    row_sums[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n = (B <= 32) ? 32u : 64u;
    for (uint step = n >> 1; step > 0; step >>= 1) {
        if (tid < step) {
            row_sums[tid] += row_sums[tid + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        out[tg_id] = row_sums[0];
    }
}
