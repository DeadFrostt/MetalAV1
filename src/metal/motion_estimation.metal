#include "common.h"

// ============================================================================
// High-Throughput Apple Silicon Motion Estimation Kernels (v3 — FP16 Exact ALU)
//
// Key Apple Silicon GPU optimizations:
//   1. Exact dynamic threadgroup memory sizing ([[threadgroup(0)]]) — maximizes
//      shader-core occupancy under Apple Family 9+ Dynamic Caching.
//   2. Native 16-bit FP16 (half4) exact-integer SAD for 8-bit pixels:
//      Apple Silicon GPUs lack native 8-bit SIMD ALU ops (uchar4 ops scalarize),
//      but have 2x-wide dual-issue FP16 ALU pipelines (~3.6 TFLOPS on M4).
//      IEEE-754 binary16 represents EVERY integer in [0, 2048] bit-exactly.
//      Summing <= 8 terms of abs(half(s) - half(r)) has max 8 * 255 = 2,040 <= 2,048
//      (100% mathematically bit-exact!) before folding into float4 (exact up to 2^24).
//   3. 4-way horizontal candidate sliding-window register reuse — loads each
//      half4/ushort4 source vector ONCE and slides two reference vectors across
//      4 horizontally adjacent candidates.
//   4. Branchless 32-bit hardware simd_min deterministic argmin reduction.
// ============================================================================

inline uint hsum_ushort4(ushort4 v) {
    return uint(v.x) + uint(v.y) + uint(v.z) + uint(v.w);
}

inline uint hsum_uint4(uint4 v) {
    return v.x + v.y + v.z + v.w;
}

inline uint hsum_float4_exact(float4 v) {
    return uint(v.x + v.y + v.z + v.w);
}

inline uint hsum_half4_exact(half4 v) {
    return uint(v.x) + uint(v.y) + uint(v.z) + uint(v.w);
}

inline void reduce_tg_best_mv(
    uint  local_sad,
    uint  local_idx,
    uint  tid,
    uint  tg_size,
    uint  simd_lane,
    uint  simd_id,
    threadgroup uint* tg_sads,
    threadgroup uint* tg_idxs,
    thread uint& out_sad,
    thread uint& out_idx)
{
    uint w_sad = simd_min(local_sad);
    uint w_idx = simd_min(local_sad == w_sad ? local_idx : 0xFFFFFFFFu);

    const uint num_sg = tg_size >> 5;
    if (simd_lane == 0) {
        tg_sads[simd_id] = w_sad;
        tg_idxs[simd_id] = w_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint b_sad = tg_sads[0];
        uint b_idx = tg_idxs[0];
        for (uint g = 1; g < num_sg; ++g) {
            if (is_better_mv(tg_sads[g], tg_idxs[g], b_sad, b_idx)) {
                b_sad = tg_sads[g];
                b_idx = tg_idxs[g];
            }
        }
        out_sad = b_sad;
        out_idx = b_idx;
    }
}

// 4-candidate horizontal sliding-window exact-integer FP16 SAD for 8-bit pixels stored in half SRAM.
// Guarantee: every half4 accumulator sums at most 8 terms (max 8 * 255 = 2,040 <= 2,048 -> bit-exact!).
inline uint4 sad4_tg_half_exact(threadgroup const half* tg_src,
                                threadgroup const half* tg_ref,
                                uint B, uint tile_stride, uint cy, uint cx)
{
    const uint tile_stride4 = tile_stride >> 2;
    threadgroup const half4* src4_base = reinterpret_cast<threadgroup const half4*>(tg_src);
    threadgroup const half4* ref4_base = reinterpret_cast<threadgroup const half4*>(tg_ref) + (cx >> 2);

    if (B == 8) {
        // 8 rows x 2 half4/row: keep separate accumulators for col0 & col1 -> 8 terms each (max 2,040)!
        half4 a0 = half4(0), a1 = half4(0), a2 = half4(0), a3 = half4(0);
        half4 b0 = half4(0), b1 = half4(0), b2 = half4(0), b3 = half4(0);
        #pragma unroll
        for (uint r = 0; r < 8; ++r) {
            threadgroup const half4* s_row = src4_base + r * 2;
            threadgroup const half4* r_row = ref4_base + (cy + r) * tile_stride4;
            half4 r0 = r_row[0];
            half4 r1 = r_row[1];
            half4 r2 = r_row[2];
            half4 s0 = s_row[0];
            half4 s1 = s_row[1];
            a0 += abs(s0 - r0);
            a1 += abs(s0 - half4(r0.yzw, r1.x));
            a2 += abs(s0 - half4(r0.zw,  r1.xy));
            a3 += abs(s0 - half4(r0.w,   r1.xyz));
            b0 += abs(s1 - r1);
            b1 += abs(s1 - half4(r1.yzw, r2.x));
            b2 += abs(s1 - half4(r1.zw,  r2.xy));
            b3 += abs(s1 - half4(r1.w,   r2.xyz));
        }
        return uint4(hsum_half4_exact(a0) + hsum_half4_exact(b0),
                     hsum_half4_exact(a1) + hsum_half4_exact(b1),
                     hsum_half4_exact(a2) + hsum_half4_exact(b2),
                     hsum_half4_exact(a3) + hsum_half4_exact(b3));
    } else if (B == 16) {
        // 16 rows x 4 half4/row: 2 rows = 8 terms per half4 lane (max 2,040 <= 2,048), fold to float4 8 times.
        float4 t0 = float4(0), t1 = float4(0), t2 = float4(0), t3 = float4(0);
        for (uint rb = 0; rb < 16; rb += 2) {
            half4 a0 = half4(0), a1 = half4(0), a2 = half4(0), a3 = half4(0);
            #pragma unroll
            for (uint dr = 0; dr < 2; ++dr) {
                uint r = rb + dr;
                threadgroup const half4* s_row = src4_base + r * 4;
                threadgroup const half4* r_row = ref4_base + (cy + r) * tile_stride4;
                half4 r_cur = r_row[0];
                #pragma unroll
                for (uint c = 0; c < 4; ++c) {
                    half4 s     = s_row[c];
                    half4 r_nxt = r_row[c + 1];
                    a0 += abs(s - r_cur);
                    a1 += abs(s - half4(r_cur.yzw, r_nxt.x));
                    a2 += abs(s - half4(r_cur.zw,  r_nxt.xy));
                    a3 += abs(s - half4(r_cur.w,   r_nxt.xyz));
                    r_cur = r_nxt;
                }
            }
            t0 += float4(a0); t1 += float4(a1); t2 += float4(a2); t3 += float4(a3);
        }
        return uint4(hsum_float4_exact(t0), hsum_float4_exact(t1),
                     hsum_float4_exact(t2), hsum_float4_exact(t3));
    } else if (B == 32) {
        // 32 rows x 8 half4/row: 1 row = 8 terms per half4 lane (max 2,040 <= 2,048), fold to float4 per row.
        float4 t0 = float4(0), t1 = float4(0), t2 = float4(0), t3 = float4(0);
        for (uint r = 0; r < 32; ++r) {
            half4 a0 = half4(0), a1 = half4(0), a2 = half4(0), a3 = half4(0);
            threadgroup const half4* s_row = src4_base + r * 8;
            threadgroup const half4* r_row = ref4_base + (cy + r) * tile_stride4;
            half4 r_cur = r_row[0];
            #pragma unroll
            for (uint c = 0; c < 8; ++c) {
                half4 s     = s_row[c];
                half4 r_nxt = r_row[c + 1];
                a0 += abs(s - r_cur);
                a1 += abs(s - half4(r_cur.yzw, r_nxt.x));
                a2 += abs(s - half4(r_cur.zw,  r_nxt.xy));
                a3 += abs(s - half4(r_cur.w,   r_nxt.xyz));
                r_cur = r_nxt;
            }
            t0 += float4(a0); t1 += float4(a1); t2 += float4(a2); t3 += float4(a3);
        }
        return uint4(hsum_float4_exact(t0), hsum_float4_exact(t1),
                     hsum_float4_exact(t2), hsum_float4_exact(t3));
    } else {
        // 64 rows x 16 half4/row: split each row into two 8-term half4 chunks (max 2,040 each), fold to float4.
        float4 t0 = float4(0), t1 = float4(0), t2 = float4(0), t3 = float4(0);
        for (uint r = 0; r < 64; ++r) {
            threadgroup const half4* s_row = src4_base + r * 16;
            threadgroup const half4* r_row = ref4_base + (cy + r) * tile_stride4;
            half4 r_cur = r_row[0];
            #pragma unroll
            for (uint half_row = 0; half_row < 2; ++half_row) {
                half4 a0 = half4(0), a1 = half4(0), a2 = half4(0), a3 = half4(0);
                uint c_base = half_row * 8;
                #pragma unroll
                for (uint c = 0; c < 8; ++c) {
                    half4 s     = s_row[c_base + c];
                    half4 r_nxt = r_row[c_base + c + 1];
                    a0 += abs(s - r_cur);
                    a1 += abs(s - half4(r_cur.yzw, r_nxt.x));
                    a2 += abs(s - half4(r_cur.zw,  r_nxt.xy));
                    a3 += abs(s - half4(r_cur.w,   r_nxt.xyz));
                    r_cur = r_nxt;
                }
                t0 += float4(a0); t1 += float4(a1); t2 += float4(a2); t3 += float4(a3);
            }
        }
        return uint4(hsum_float4_exact(t0), hsum_float4_exact(t1),
                     hsum_float4_exact(t2), hsum_float4_exact(t3));
    }
}

kernel void me_full_search_u8(
    device const uchar*           src    [[buffer(0)]],
    device const uchar*           ref    [[buffer(1)]],
    device const SearchBlockDesc* blocks [[buffer(2)]],
    device MotionVectorResult*    out    [[buffer(3)]],
    constant MeParams&            params [[buffer(4)]],
    threadgroup half*             tg_mem [[threadgroup(0)]],
    uint tg_id     [[threadgroup_position_in_grid]],
    uint tid       [[thread_position_in_threadgroup]],
    uint tg_size   [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= params.num_blocks) return;

    const uint B  = params.block_size;
    const int  rx = params.search_rx;
    const int  ry = params.search_ry;
    const SearchBlockDesc blk = blocks[tg_id];

    const int max_x = int(params.width) - int(B);
    const int max_y = int(params.height) - int(B);

    const int ref_x0 = clamp(int(blk.src_x) + int(blk.center_x) - rx, 0, max_x);
    const int ref_y0 = clamp(int(blk.src_y) + int(blk.center_y) - ry, 0, max_y);
    const int ref_x1 = clamp(int(blk.src_x) + int(blk.center_x) + rx, 0, max_x);
    const int ref_y1 = clamp(int(blk.src_y) + int(blk.center_y) + ry, 0, max_y);

    const uint sw = uint(ref_x1 - ref_x0 + 1);
    const uint sh = uint(ref_y1 - ref_y0 + 1);

    threadgroup half* tg_src = tg_mem;
    threadgroup half* tg_ref = tg_mem + (B * B);

    threadgroup uint tg_sads[8];
    threadgroup uint tg_idxs[8];

    // 1. Cooperatively load & widen source block (B x B) to exact half values ONCE
    const uint src_elems = B * B;
    for (uint i = tid; i < src_elems; i += tg_size) {
        uint r = i / B;
        uint c = i - r * B;
        tg_src[i] = half(src[(blk.src_y + r) * params.src_stride + (blk.src_x + c)]);
    }

    // 2. Cooperatively load & widen reference search tile into threadgroup SRAM ONCE
    const uint tile_w      = (sw - 1) + B;
    const uint tile_h      = (sh - 1) + B;
    const uint tile_stride = params.tile_stride;
    const bool use_tg_ref  = (params.use_tg_ref != 0u) && (tile_stride >= tile_w + 4u);

    if (use_tg_ref) {
        const uint load_elems = tile_stride * tile_h;
        for (uint i = tid; i < load_elems; i += tg_size) {
            uint r = i / tile_stride;
            uint c = i - r * tile_stride;
            half val = half(0);
            if (c < tile_w) {
                val = half(ref[(uint(ref_y0) + r) * params.ref_stride + (uint(ref_x0) + c)]);
            }
            tg_ref[i] = val;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint best_sad = 0xFFFFFFFFu;
    uint best_idx = 0xFFFFFFFFu;

    const uint groups_x   = (sw + 3u) >> 2;
    const uint num_groups = groups_x * sh;

    if (use_tg_ref) {
        for (uint g = tid; g < num_groups; g += tg_size) {
            uint cy      = g / groups_x;
            uint gx      = g - cy * groups_x;
            uint cx      = gx << 2;
            uint base_ci = cy * sw + cx;

            uint4 s4 = sad4_tg_half_exact(tg_src, tg_ref, B, tile_stride, cy, cx);

            if (is_better_mv(s4.x, base_ci + 0u, best_sad, best_idx)) { best_sad = s4.x; best_idx = base_ci + 0u; }
            if (cx + 1u < sw && is_better_mv(s4.y, base_ci + 1u, best_sad, best_idx)) { best_sad = s4.y; best_idx = base_ci + 1u; }
            if (cx + 2u < sw && is_better_mv(s4.z, base_ci + 2u, best_sad, best_idx)) { best_sad = s4.z; best_idx = base_ci + 2u; }
            if (cx + 3u < sw && is_better_mv(s4.w, base_ci + 3u, best_sad, best_idx)) { best_sad = s4.w; best_idx = base_ci + 3u; }
        }
    } else {
        for (uint g = tid; g < num_groups; g += tg_size) {
            uint cy     = g / groups_x;
            uint gx     = g - cy * groups_x;
            uint cx     = gx << 2;
            uint ry_pos = uint(ref_y0) + cy;
            uint rx_pos = uint(ref_x0) + cx;
            uint rem    = min(4u, sw - cx);

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint r = 0; r < B; ++r) {
                const uint s_off = r * B;
                device const uchar* r_ptr = ref + (ry_pos + r) * params.ref_stride + rx_pos;
                for (uint c = 0; c < B; ++c) {
                    float sv = float(tg_src[s_off + c]);
                    s0 += abs(sv - float(r_ptr[c + 0]));
                    if (rem > 1u) s1 += abs(sv - float(r_ptr[c + 1]));
                    if (rem > 2u) s2 += abs(sv - float(r_ptr[c + 2]));
                    if (rem > 3u) s3 += abs(sv - float(r_ptr[c + 3]));
                }
            }
            uint base_ci = cy * sw + cx;
            if (is_better_mv(uint(s0), base_ci + 0u, best_sad, best_idx)) { best_sad = uint(s0); best_idx = base_ci + 0u; }
            if (rem > 1u && is_better_mv(uint(s1), base_ci + 1u, best_sad, best_idx)) { best_sad = uint(s1); best_idx = base_ci + 1u; }
            if (rem > 2u && is_better_mv(uint(s2), base_ci + 2u, best_sad, best_idx)) { best_sad = uint(s2); best_idx = base_ci + 2u; }
            if (rem > 3u && is_better_mv(uint(s3), base_ci + 3u, best_sad, best_idx)) { best_sad = uint(s3); best_idx = base_ci + 3u; }
        }
    }

    uint final_sad = 0;
    uint final_idx = 0;
    reduce_tg_best_mv(best_sad, best_idx, tid, tg_size, simd_lane, simd_id, tg_sads, tg_idxs, final_sad, final_idx);

    if (tid == 0) {
        uint best_cy = final_idx / sw;
        uint best_cx = final_idx - best_cy * sw;
        int  mvx     = (ref_x0 + int(best_cx)) - int(blk.src_x);
        int  mvy     = (ref_y0 + int(best_cy)) - int(blk.src_y);
        out[tg_id]   = MotionVectorResult{short(mvx), short(mvy), final_sad};
    }
}

// ============================================================================
// 10-bit (uint16_t) Full-Search Motion Estimation
// Uses native ushort4 sliding-window vector loads + exact 16-bit/32-bit ALU
// (or exact half4 2-term chunks). For 10-bit (0..1023), 2 terms max = 2046 <= 2048!
// Wait: float4(abs(half4(s) - half4(r))) runs on dual-issue FP16/FP32 pipes with
// ZERO overflow across ALL block sizes (max 64x64x1023 = 4.19M << 2^24)!
// ============================================================================

inline uint4 sad4_tg_u16_fp(threadgroup const half* tg_src,
                            threadgroup const half* tg_ref,
                            uint B, uint tile_stride, uint cy, uint cx)
{
    const uint cols4        = B >> 2;
    const uint tile_stride4 = tile_stride >> 2;
    threadgroup const half4* src4_base = reinterpret_cast<threadgroup const half4*>(tg_src);
    threadgroup const half4* ref4_base = reinterpret_cast<threadgroup const half4*>(tg_ref) + (cx >> 2);

    // Every pair of half4 ops has max 2 * 1023 = 2,046 <= 2,048 (100% bit-exact in binary16!),
    // then immediately folds into float4 (100% bit-exact up to 16,777,216!).
    float4 t0 = float4(0), t1 = float4(0), t2 = float4(0), t3 = float4(0);
    for (uint r = 0; r < B; ++r) {
        threadgroup const half4* s_row = src4_base + r * cols4;
        threadgroup const half4* r_row = ref4_base + (cy + r) * tile_stride4;
        half4 r_cur = r_row[0];
        for (uint c = 0; c < cols4; c += 2) {
            half4 s0 = s_row[c + 0];
            half4 r1 = r_row[c + 1];
            half4 s1 = s_row[c + 1];
            half4 r2 = r_row[c + 2];

            half4 d0 = abs(s0 - r_cur)                  + abs(s1 - r1);
            half4 d1 = abs(s0 - half4(r_cur.yzw, r1.x)) + abs(s1 - half4(r1.yzw, r2.x));
            half4 d2 = abs(s0 - half4(r_cur.zw,  r1.xy))+ abs(s1 - half4(r1.zw,  r2.xy));
            half4 d3 = abs(s0 - half4(r_cur.w,   r1.xyz))+abs(s1 - half4(r1.w,   r2.xyz));

            t0 += float4(d0);
            t1 += float4(d1);
            t2 += float4(d2);
            t3 += float4(d3);
            r_cur = r2;
        }
    }
    return uint4(hsum_float4_exact(t0), hsum_float4_exact(t1),
                 hsum_float4_exact(t2), hsum_float4_exact(t3));
}

kernel void me_full_search_u16(
    device const ushort*          src    [[buffer(0)]],
    device const ushort*          ref    [[buffer(1)]],
    device const SearchBlockDesc* blocks [[buffer(2)]],
    device MotionVectorResult*    out    [[buffer(3)]],
    constant MeParams&            params [[buffer(4)]],
    threadgroup half*             tg_mem [[threadgroup(0)]],
    uint tg_id     [[threadgroup_position_in_grid]],
    uint tid       [[thread_position_in_threadgroup]],
    uint tg_size   [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= params.num_blocks) return;

    const uint B  = params.block_size;
    const int  rx = params.search_rx;
    const int  ry = params.search_ry;
    const SearchBlockDesc blk = blocks[tg_id];

    const int max_x = int(params.width) - int(B);
    const int max_y = int(params.height) - int(B);

    const int ref_x0 = clamp(int(blk.src_x) + int(blk.center_x) - rx, 0, max_x);
    const int ref_y0 = clamp(int(blk.src_y) + int(blk.center_y) - ry, 0, max_y);
    const int ref_x1 = clamp(int(blk.src_x) + int(blk.center_x) + rx, 0, max_x);
    const int ref_y1 = clamp(int(blk.src_y) + int(blk.center_y) + ry, 0, max_y);

    const uint sw = uint(ref_x1 - ref_x0 + 1);
    const uint sh = uint(ref_y1 - ref_y0 + 1);

    threadgroup half* tg_src = tg_mem;
    threadgroup half* tg_ref = tg_mem + (B * B);

    threadgroup uint tg_sads[8];
    threadgroup uint tg_idxs[8];

    const uint src_elems = B * B;
    for (uint i = tid; i < src_elems; i += tg_size) {
        uint r = i / B;
        uint c = i - r * B;
        tg_src[i] = half(src[(blk.src_y + r) * params.src_stride + (blk.src_x + c)]);
    }

    const uint tile_w      = (sw - 1) + B;
    const uint tile_h      = (sh - 1) + B;
    const uint tile_stride = params.tile_stride;
    const bool use_tg_ref  = (params.use_tg_ref != 0u) && (tile_stride >= tile_w + 4u);

    if (use_tg_ref) {
        const uint load_elems = tile_stride * tile_h;
        for (uint i = tid; i < load_elems; i += tg_size) {
            uint r = i / tile_stride;
            uint c = i - r * tile_stride;
            tg_ref[i] = (c < tile_w) ? half(ref[(uint(ref_y0) + r) * params.ref_stride + (uint(ref_x0) + c)]) : half(0);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint best_sad = 0xFFFFFFFFu;
    uint best_idx = 0xFFFFFFFFu;

    const uint groups_x   = (sw + 3u) >> 2;
    const uint num_groups = groups_x * sh;

    if (use_tg_ref) {
        for (uint g = tid; g < num_groups; g += tg_size) {
            uint cy      = g / groups_x;
            uint gx      = g - cy * groups_x;
            uint cx      = gx << 2;
            uint base_ci = cy * sw + cx;

            uint4 s4 = sad4_tg_u16_fp(tg_src, tg_ref, B, tile_stride, cy, cx);

            if (is_better_mv(s4.x, base_ci + 0u, best_sad, best_idx)) { best_sad = s4.x; best_idx = base_ci + 0u; }
            if (cx + 1u < sw && is_better_mv(s4.y, base_ci + 1u, best_sad, best_idx)) { best_sad = s4.y; best_idx = base_ci + 1u; }
            if (cx + 2u < sw && is_better_mv(s4.z, base_ci + 2u, best_sad, best_idx)) { best_sad = s4.z; best_idx = base_ci + 2u; }
            if (cx + 3u < sw && is_better_mv(s4.w, base_ci + 3u, best_sad, best_idx)) { best_sad = s4.w; best_idx = base_ci + 3u; }
        }
    } else {
        for (uint g = tid; g < num_groups; g += tg_size) {
            uint cy     = g / groups_x;
            uint gx     = g - cy * groups_x;
            uint cx     = gx << 2;
            uint ry_pos = uint(ref_y0) + cy;
            uint rx_pos = uint(ref_x0) + cx;
            uint rem    = min(4u, sw - cx);

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint r = 0; r < B; ++r) {
                const uint s_off = r * B;
                device const ushort* r_ptr = ref + (ry_pos + r) * params.ref_stride + rx_pos;
                for (uint c = 0; c < B; ++c) {
                    float sv = float(tg_src[s_off + c]);
                    s0 += abs(sv - float(r_ptr[c + 0]));
                    if (rem > 1u) s1 += abs(sv - float(r_ptr[c + 1]));
                    if (rem > 2u) s2 += abs(sv - float(r_ptr[c + 2]));
                    if (rem > 3u) s3 += abs(sv - float(r_ptr[c + 3]));
                }
            }
            uint base_ci = cy * sw + cx;
            if (is_better_mv(uint(s0), base_ci + 0u, best_sad, best_idx)) { best_sad = uint(s0); best_idx = base_ci + 0u; }
            if (rem > 1u && is_better_mv(uint(s1), base_ci + 1u, best_sad, best_idx)) { best_sad = uint(s1); best_idx = base_ci + 1u; }
            if (rem > 2u && is_better_mv(uint(s2), base_ci + 2u, best_sad, best_idx)) { best_sad = uint(s2); best_idx = base_ci + 2u; }
            if (rem > 3u && is_better_mv(uint(s3), base_ci + 3u, best_sad, best_idx)) { best_sad = uint(s3); best_idx = base_ci + 3u; }
        }
    }

    uint final_sad = 0;
    uint final_idx = 0;
    reduce_tg_best_mv(best_sad, best_idx, tid, tg_size, simd_lane, simd_id, tg_sads, tg_idxs, final_sad, final_idx);

    if (tid == 0) {
        uint best_cy = final_idx / sw;
        uint best_cx = final_idx - best_cy * sw;
        int  mvx     = (ref_x0 + int(best_cx)) - int(blk.src_x);
        int  mvy     = (ref_y0 + int(best_cy)) - int(blk.src_y);
        out[tg_id]   = MotionVectorResult{short(mvx), short(mvy), final_sad};
    }
}

// ============================================================================
// SVT-AV1 Style Open-Loop 64x64 Multi-Partition Motion Estimation (8-bit, v3 FP16)
//
// Each thread owns one 8x8 sub-block and computes 4 horizontally adjacent
// candidates simultaneously in PURE exact-integer FP16 (2 half4 accumulators x
// 8 rows = 8 terms per lane -> max 2,040 <= 2,048 -> ZERO inner-loop folds!),
// then merges 8x8 -> 16x16 -> 32x32 -> 64x32 via zero-barrier simd_shuffle_xor!
// ============================================================================

constant uint kMultipStrips  = 4;
constant uint kMultipTgSize  = kMultipStrips * 64;  // 256 threads
constant uint kSb64PartCount = 85;

inline uint4 simd_xor_u4(uint4 v, ushort mask) {
    return uint4(simd_shuffle_xor(v.x, mask),
                 simd_shuffle_xor(v.y, mask),
                 simd_shuffle_xor(v.z, mask),
                 simd_shuffle_xor(v.w, mask));
}

kernel void me_sb64_multip_u8(
    device const uchar*           src    [[buffer(0)]],
    device const uchar*           ref    [[buffer(1)]],
    device const SearchBlockDesc* blocks [[buffer(2)]],
    device MotionVectorResult*    out    [[buffer(3)]],
    constant MeParams&            params [[buffer(4)]],
    threadgroup half*             tg_mem [[threadgroup(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]])
{
    if (tg_id >= params.num_blocks) return;

    const SearchBlockDesc blk = blocks[tg_id];
    const int rx = params.search_rx;
    const int ry = params.search_ry;

    const int max_x = int(params.width) - 64;
    const int max_y = int(params.height) - 64;

    const int ref_x0 = clamp(int(blk.src_x) + int(blk.center_x) - rx, 0, max_x);
    const int ref_y0 = clamp(int(blk.src_y) + int(blk.center_y) - ry, 0, max_y);
    const int ref_x1 = clamp(int(blk.src_x) + int(blk.center_x) + rx, 0, max_x);
    const int ref_y1 = clamp(int(blk.src_y) + int(blk.center_y) + ry, 0, max_y);

    const uint sw = uint(ref_x1 - ref_x0 + 1);
    const uint sh = uint(ref_y1 - ref_y0 + 1);

    threadgroup half* tg_src = tg_mem;
    threadgroup half* tg_ref = tg_mem + 4096;

    threadgroup uint4 tg_half64[kMultipStrips][2];
    threadgroup uint  tg_best_sad[kMultipStrips][kSb64PartCount];
    threadgroup uint  tg_best_idx[kMultipStrips][kSb64PartCount];

    for (uint i = tid; i < 4096; i += kMultipTgSize) {
        uint r = i >> 6;
        uint c = i & 63u;
        tg_src[i] = half(src[(blk.src_y + r) * params.src_stride + (blk.src_x + c)]);
    }

    const uint tile_w      = (sw - 1) + 64;
    const uint tile_h      = (sh - 1) + 64;
    const uint tile_stride = params.tile_stride;
    const bool use_tg_ref  = (params.use_tg_ref != 0u) && (tile_stride >= tile_w + 4u);

    if (use_tg_ref) {
        const uint load_elems = tile_stride * tile_h;
        for (uint i = tid; i < load_elems; i += kMultipTgSize) {
            uint r = i / tile_stride;
            uint c = i - r * tile_stride;
            tg_ref[i] = (c < tile_w) ? half(ref[(uint(ref_y0) + r) * params.ref_stride + (uint(ref_x0) + c)]) : half(0);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint strip   = tid >> 6;     // 0..3
    const uint sub     = tid & 63u;    // 0..63
    const uint bx      = sub & 7u;     // 0..7
    const uint by      = sub >> 3;     // 0..7
    const uint half_id = sub >> 5;     // 0 or 1

    uint b8_sad  = 0xFFFFFFFFu, b8_idx  = 0xFFFFFFFFu;
    uint b16_sad = 0xFFFFFFFFu, b16_idx = 0xFFFFFFFFu;
    uint b32_sad = 0xFFFFFFFFu, b32_idx = 0xFFFFFFFFu;
    uint b64_sad = 0xFFFFFFFFu, b64_idx = 0xFFFFFFFFu;

    const bool is_16_leader = ((bx & 1u) == 0u) && ((by & 1u) == 0u);
    const bool is_32_leader = ((bx & 3u) == 0u) && ((by & 3u) == 0u);

    const uint groups_x   = (sw + 3u) >> 2;
    const uint num_groups = groups_x * sh;
    const uint num_rounds = (num_groups + kMultipStrips - 1) / kMultipStrips;

    const uint tile_stride4 = tile_stride >> 2;
    threadgroup const half4* src4_base = reinterpret_cast<threadgroup const half4*>(tg_src);
    threadgroup const half4* ref4_base = reinterpret_cast<threadgroup const half4*>(tg_ref);

    for (uint round = 0; round < num_rounds; ++round) {
        const uint g       = round * kMultipStrips + strip;
        const bool valid_g = (g < num_groups);

        uint4 s8 = uint4(0);
        uint  cy = 0, cx = 0, base_ci = 0;

        if (valid_g) {
            cy      = g / groups_x;
            uint gx = g - cy * groups_x;
            cx      = gx << 2;
            base_ci = cy * sw + cx;

            const uint s_base_y = by << 3;
            const uint s_base_x = bx << 3;

            if (use_tg_ref) {
                half4 a0 = half4(0), a1 = half4(0), a2 = half4(0), a3 = half4(0);
                half4 b0 = half4(0), b1 = half4(0), b2 = half4(0), b3 = half4(0);
                const uint r_x4 = (cx + s_base_x) >> 2;
                const uint s_x4 = s_base_x >> 2;
                #pragma unroll
                for (uint r = 0; r < 8; ++r) {
                    threadgroup const half4* s_row = src4_base + (s_base_y + r) * 16 + s_x4;
                    threadgroup const half4* r_row = ref4_base + (cy + s_base_y + r) * tile_stride4 + r_x4;
                    half4 r0  = r_row[0];
                    half4 r1  = r_row[1];
                    half4 r2  = r_row[2];
                    half4 sv0 = s_row[0];
                    half4 sv1 = s_row[1];

                    a0 += abs(sv0 - r0);
                    a1 += abs(sv0 - half4(r0.yzw, r1.x));
                    a2 += abs(sv0 - half4(r0.zw,  r1.xy));
                    a3 += abs(sv0 - half4(r0.w,   r1.xyz));

                    b0 += abs(sv1 - r1);
                    b1 += abs(sv1 - half4(r1.yzw, r2.x));
                    b2 += abs(sv1 - half4(r1.zw,  r2.xy));
                    b3 += abs(sv1 - half4(r1.w,   r2.xyz));
                }
                s8 = uint4(hsum_half4_exact(a0) + hsum_half4_exact(b0),
                           hsum_half4_exact(a1) + hsum_half4_exact(b1),
                           hsum_half4_exact(a2) + hsum_half4_exact(b2),
                           hsum_half4_exact(a3) + hsum_half4_exact(b3));
            } else {
                const uint r_base_y = uint(ref_y0) + cy + s_base_y;
                const uint r_base_x = uint(ref_x0) + cx + s_base_x;
                const uint rem = min(4u, sw - cx);
                for (uint r = 0; r < 8; ++r) {
                    const uint s_off = (s_base_y + r) * 64 + s_base_x;
                    device const uchar* r_ptr = ref + (r_base_y + r) * params.ref_stride + r_base_x;
                    for (uint c = 0; c < 8; ++c) {
                        uint sv = uint(tg_src[s_off + c]);
                        s8.x += uint(absdiff(sv, uint(r_ptr[c + 0])));
                        if (rem > 1u) s8.y += uint(absdiff(sv, uint(r_ptr[c + 1])));
                        if (rem > 2u) s8.z += uint(absdiff(sv, uint(r_ptr[c + 2])));
                        if (rem > 3u) s8.w += uint(absdiff(sv, uint(r_ptr[c + 3])));
                    }
                }
            }

            if (is_better_mv(s8.x, base_ci + 0u, b8_sad, b8_idx)) { b8_sad = s8.x; b8_idx = base_ci + 0u; }
            if (cx + 1u < sw && is_better_mv(s8.y, base_ci + 1u, b8_sad, b8_idx)) { b8_sad = s8.y; b8_idx = base_ci + 1u; }
            if (cx + 2u < sw && is_better_mv(s8.z, base_ci + 2u, b8_sad, b8_idx)) { b8_sad = s8.z; b8_idx = base_ci + 2u; }
            if (cx + 3u < sw && is_better_mv(s8.w, base_ci + 3u, b8_sad, b8_idx)) { b8_sad = s8.w; b8_idx = base_ci + 3u; }
        }

        uint4 s16 = s8 + simd_xor_u4(s8, 1);
        s16      += simd_xor_u4(s16, 8);
        if (valid_g && is_16_leader) {
            if (is_better_mv(s16.x, base_ci + 0u, b16_sad, b16_idx)) { b16_sad = s16.x; b16_idx = base_ci + 0u; }
            if (cx + 1u < sw && is_better_mv(s16.y, base_ci + 1u, b16_sad, b16_idx)) { b16_sad = s16.y; b16_idx = base_ci + 1u; }
            if (cx + 2u < sw && is_better_mv(s16.z, base_ci + 2u, b16_sad, b16_idx)) { b16_sad = s16.z; b16_idx = base_ci + 2u; }
            if (cx + 3u < sw && is_better_mv(s16.w, base_ci + 3u, b16_sad, b16_idx)) { b16_sad = s16.w; b16_idx = base_ci + 3u; }
        }

        uint4 s32 = s16 + simd_xor_u4(s16, 2);
        s32      += simd_xor_u4(s32, 16);
        if (valid_g && is_32_leader) {
            if (is_better_mv(s32.x, base_ci + 0u, b32_sad, b32_idx)) { b32_sad = s32.x; b32_idx = base_ci + 0u; }
            if (cx + 1u < sw && is_better_mv(s32.y, base_ci + 1u, b32_sad, b32_idx)) { b32_sad = s32.y; b32_idx = base_ci + 1u; }
            if (cx + 2u < sw && is_better_mv(s32.z, base_ci + 2u, b32_sad, b32_idx)) { b32_sad = s32.z; b32_idx = base_ci + 2u; }
            if (cx + 3u < sw && is_better_mv(s32.w, base_ci + 3u, b32_sad, b32_idx)) { b32_sad = s32.w; b32_idx = base_ci + 3u; }
        }

        uint4 s64_half = s32 + simd_xor_u4(s32, 4);
        if ((sub & 31u) == 0u) {
            tg_half64[strip][half_id] = s64_half;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_g && sub == 0u) {
            uint4 s64 = tg_half64[strip][0] + tg_half64[strip][1];
            if (is_better_mv(s64.x, base_ci + 0u, b64_sad, b64_idx)) { b64_sad = s64.x; b64_idx = base_ci + 0u; }
            if (cx + 1u < sw && is_better_mv(s64.y, base_ci + 1u, b64_sad, b64_idx)) { b64_sad = s64.y; b64_idx = base_ci + 1u; }
            if (cx + 2u < sw && is_better_mv(s64.z, base_ci + 2u, b64_sad, b64_idx)) { b64_sad = s64.z; b64_idx = base_ci + 2u; }
            if (cx + 3u < sw && is_better_mv(s64.w, base_ci + 3u, b64_sad, b64_idx)) { b64_sad = s64.w; b64_idx = base_ci + 3u; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tg_best_sad[strip][21u + sub] = b8_sad;
    tg_best_idx[strip][21u + sub] = b8_idx;

    if (is_16_leader) {
        uint idx16 = (by >> 1) * 4u + (bx >> 1);
        tg_best_sad[strip][5u + idx16] = b16_sad;
        tg_best_idx[strip][5u + idx16] = b16_idx;
    }
    if (is_32_leader) {
        uint idx32 = (by >> 2) * 2u + (bx >> 2);
        tg_best_sad[strip][1u + idx32] = b32_sad;
        tg_best_idx[strip][1u + idx32] = b32_idx;
    }
    if (sub == 0u) {
        tg_best_sad[strip][0u] = b64_sad;
        tg_best_idx[strip][0u] = b64_idx;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < kSb64PartCount) {
        uint best_sad = tg_best_sad[0][tid];
        uint best_idx = tg_best_idx[0][tid];
        #pragma unroll
        for (uint s = 1; s < kMultipStrips; ++s) {
            if (is_better_mv(tg_best_sad[s][tid], tg_best_idx[s][tid], best_sad, best_idx)) {
                best_sad = tg_best_sad[s][tid];
                best_idx = tg_best_idx[s][tid];
            }
        }

        uint best_cy = best_idx / sw;
        uint best_cx = best_idx - best_cy * sw;
        int  mvx     = (ref_x0 + int(best_cx)) - int(blk.src_x);
        int  mvy     = (ref_y0 + int(best_cy)) - int(blk.src_y);
        out[tg_id * kSb64PartCount + tid] = MotionVectorResult{short(mvx), short(mvy), best_sad};
    }
}
