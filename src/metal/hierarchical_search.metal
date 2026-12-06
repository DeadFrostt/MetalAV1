#include "common.h"

// ============================================================================
// Two-Level Hierarchical Motion Estimation (HME -> Fine ME, v3 — FP16 Exact ALU)
// ============================================================================

kernel void downsample_2x2_box_u8(
    device const uchar*        src    [[buffer(0)]],
    device uchar*              dst    [[buffer(1)]],
    constant DownsampleParams& params [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.dst_width || gid.y >= params.dst_height) return;

    const uint sx0 = min(gid.x * 2u,      params.src_width  - 1u);
    const uint sx1 = min(gid.x * 2u + 1u, params.src_width  - 1u);
    const uint sy0 = min(gid.y * 2u,      params.src_height - 1u);
    const uint sy1 = min(gid.y * 2u + 1u, params.src_height - 1u);

    uint sum = uint(src[sy0 * params.src_stride + sx0]) +
               uint(src[sy0 * params.src_stride + sx1]) +
               uint(src[sy1 * params.src_stride + sx0]) +
               uint(src[sy1 * params.src_stride + sx1]) + 2u;

    dst[gid.y * params.dst_stride + gid.x] = uchar(sum >> 2);
}

inline uint hme_hsum_float4_exact(float4 v) {
    return uint(v.x + v.y + v.z + v.w);
}

inline uint hme_hsum_half4_exact(half4 v) {
    return uint(v.x) + uint(v.y) + uint(v.z) + uint(v.w);
}

inline uint4 hme_sad4_tg_half_exact(threadgroup const half* tg_src,
                                    threadgroup const half* tg_ref,
                                    uint B, uint tile_stride, uint cy, uint cx)
{
    const uint tile_stride4 = tile_stride >> 2;
    threadgroup const half4* src4_base = reinterpret_cast<threadgroup const half4*>(tg_src);
    threadgroup const half4* ref4_base = reinterpret_cast<threadgroup const half4*>(tg_ref) + (cx >> 2);

    if (B == 8) {
        half4 a0 = half4(0), a1 = half4(0), a2 = half4(0), a3 = half4(0);
        half4 b0 = half4(0), b1 = half4(0), b2 = half4(0), b3 = half4(0);
        #pragma unroll
        for (uint r = 0; r < 8; ++r) {
            threadgroup const half4* s_row = src4_base + r * 2;
            threadgroup const half4* r_row = ref4_base + (cy + r) * tile_stride4;
            half4 r0 = r_row[0], r1 = r_row[1], r2 = r_row[2];
            half4 s0 = s_row[0], s1 = s_row[1];
            a0 += abs(s0 - r0);
            a1 += abs(s0 - half4(r0.yzw, r1.x));
            a2 += abs(s0 - half4(r0.zw,  r1.xy));
            a3 += abs(s0 - half4(r0.w,   r1.xyz));
            b0 += abs(s1 - r1);
            b1 += abs(s1 - half4(r1.yzw, r2.x));
            b2 += abs(s1 - half4(r1.zw,  r2.xy));
            b3 += abs(s1 - half4(r1.w,   r2.xyz));
        }
        return uint4(hme_hsum_half4_exact(a0) + hme_hsum_half4_exact(b0),
                     hme_hsum_half4_exact(a1) + hme_hsum_half4_exact(b1),
                     hme_hsum_half4_exact(a2) + hme_hsum_half4_exact(b2),
                     hme_hsum_half4_exact(a3) + hme_hsum_half4_exact(b3));
    } else if (B == 16) {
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
        return uint4(hme_hsum_float4_exact(t0), hme_hsum_float4_exact(t1),
                     hme_hsum_float4_exact(t2), hme_hsum_float4_exact(t3));
    } else if (B == 32) {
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
        return uint4(hme_hsum_float4_exact(t0), hme_hsum_float4_exact(t1),
                     hme_hsum_float4_exact(t2), hme_hsum_float4_exact(t3));
    } else {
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
        return uint4(hme_hsum_float4_exact(t0), hme_hsum_float4_exact(t1),
                     hme_hsum_float4_exact(t2), hme_hsum_float4_exact(t3));
    }
}

kernel void hme_fine_refine_u8(
    device const uchar*              src        [[buffer(0)]],
    device const uchar*              ref        [[buffer(1)]],
    device const MotionVectorResult* coarse_mvs [[buffer(2)]],
    device MotionVectorResult*       out        [[buffer(3)]],
    constant HmeFineParams&          params     [[buffer(4)]],
    threadgroup half*                tg_mem     [[threadgroup(0)]],
    uint tg_id     [[threadgroup_position_in_grid]],
    uint tid       [[thread_position_in_threadgroup]],
    uint tg_size   [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]])
{
    const uint num_blocks = params.blocks_x * params.blocks_y;
    if (tg_id >= num_blocks) return;

    const uint B  = params.block_size;
    const uint by = tg_id / params.blocks_x;
    const uint bx = tg_id - by * params.blocks_x;
    const uint src_x = bx * B;
    const uint src_y = by * B;

    const MotionVectorResult cmv = coarse_mvs[tg_id];
    const int center_x = int(cmv.mvx) * 2;
    const int center_y = int(cmv.mvy) * 2;

    const int max_x = int(params.width) - int(B);
    const int max_y = int(params.height) - int(B);

    const int ref_x0 = clamp(int(src_x) + center_x - params.fine_rx, 0, max_x);
    const int ref_y0 = clamp(int(src_y) + center_y - params.fine_ry, 0, max_y);
    const int ref_x1 = clamp(int(src_x) + center_x + params.fine_rx, 0, max_x);
    const int ref_y1 = clamp(int(src_y) + center_y + params.fine_ry, 0, max_y);

    const uint sw = uint(ref_x1 - ref_x0 + 1);
    const uint sh = uint(ref_y1 - ref_y0 + 1);
    const uint num_cands = sw * sh;

    threadgroup half* tg_src = tg_mem;
    threadgroup half* tg_ref = tg_mem + (B * B);

    threadgroup uint tg_sads[8];
    threadgroup uint tg_idxs[8];

    const uint src_elems = B * B;
    for (uint i = tid; i < src_elems; i += tg_size) {
        uint r = i / B;
        uint c = i - r * B;
        tg_src[i] = half(src[(src_y + r) * params.src_stride + (src_x + c)]);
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

            uint4 s4 = hme_sad4_tg_half_exact(tg_src, tg_ref, B, tile_stride, cy, cx);
            if (is_better_mv(s4.x, base_ci + 0u, best_sad, best_idx)) { best_sad = s4.x; best_idx = base_ci + 0u; }
            if (cx + 1u < sw && is_better_mv(s4.y, base_ci + 1u, best_sad, best_idx)) { best_sad = s4.y; best_idx = base_ci + 1u; }
            if (cx + 2u < sw && is_better_mv(s4.z, base_ci + 2u, best_sad, best_idx)) { best_sad = s4.z; best_idx = base_ci + 2u; }
            if (cx + 3u < sw && is_better_mv(s4.w, base_ci + 3u, best_sad, best_idx)) { best_sad = s4.w; best_idx = base_ci + 3u; }
        }
    } else {
        for (uint ci = tid; ci < num_cands; ci += tg_size) {
            uint cy = ci / sw;
            uint cx = ci - cy * sw;
            uint rx_pos = uint(ref_x0) + cx;
            uint ry_pos = uint(ref_y0) + cy;
            uint sad = 0;
            for (uint r = 0; r < B; ++r) {
                const uint s_off = r * B;
                device const uchar* r_ptr = ref + (ry_pos + r) * params.ref_stride + rx_pos;
                for (uint c = 0; c < B; ++c) {
                    sad += uint(absdiff(uint(tg_src[s_off + c]), uint(r_ptr[c])));
                }
            }
            if (is_better_mv(sad, ci, best_sad, best_idx)) {
                best_sad = sad;
                best_idx = ci;
            }
        }
    }

    if (tid == 0) {
        const bool zero_in_window = (int(src_x) >= ref_x0 && int(src_x) <= ref_x1 &&
                                     int(src_y) >= ref_y0 && int(src_y) <= ref_y1);
        if (!zero_in_window) {
            uint zsad = 0;
            for (uint r = 0; r < B; ++r) {
                const uint s_off = r * B;
                device const uchar* r_ptr = ref + (src_y + r) * params.ref_stride + src_x;
                for (uint c = 0; c < B; ++c) {
                    zsad += uint(absdiff(uint(tg_src[s_off + c]), uint(r_ptr[c])));
                }
            }
            if (is_better_mv(zsad, num_cands, best_sad, best_idx)) {
                best_sad = zsad;
                best_idx = num_cands;
            }
        }
    }

    uint w_sad = simd_min(best_sad);
    uint w_idx = simd_min(best_sad == w_sad ? best_idx : 0xFFFFFFFFu);

    const uint num_sg = tg_size >> 5;
    if (simd_lane == 0) {
        tg_sads[simd_id] = w_sad;
        tg_idxs[simd_id] = w_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint final_sad = tg_sads[0];
        uint final_idx = tg_idxs[0];
        for (uint g = 1; g < num_sg; ++g) {
            if (is_better_mv(tg_sads[g], tg_idxs[g], final_sad, final_idx)) {
                final_sad = tg_sads[g];
                final_idx = tg_idxs[g];
            }
        }

        if (final_idx == num_cands) {
            out[tg_id] = MotionVectorResult{0, 0, final_sad};
        } else {
            uint best_cy = final_idx / sw;
            uint best_cx = final_idx - best_cy * sw;
            int  mvx     = (ref_x0 + int(best_cx)) - int(src_x);
            int  mvy     = (ref_y0 + int(best_cy)) - int(src_y);
            out[tg_id]   = MotionVectorResult{short(mvx), short(mvy), final_sad};
        }
    }
}
