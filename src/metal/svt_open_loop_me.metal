#include "common.h"

// ============================================================================
// SVT-AV1 Integrated Open-Loop HME + 85-Partition 64x64 ME Metal Kernels
//
// Designed directly for SVT-AV1's padded EbPictureBufferDesc planes:
//   - y_buffer origin is at byte offset `origin_offset = border * stride + border`
//   - Valid padded pixels exist in [-border .. width + border)
//   - Supports SUB_SAD_SEARCH (every other row, << 1) for 2x higher GPU speed
//     and exact distortion-scale parity with SVT-AV1's rate control & ref pruning.
//   - Outputs 85 partitions ALREADY in SVT-AV1's Z-order (0..84) with packed
//     uint32_t MV = (uint(ushort(mvy)) << 16) | uint(ushort(mvx)) for single-memcpy
//     CPU consumption!
// ============================================================================

struct SvtHmeParams {
    uint width;
    uint height;
    uint src_stride;
    uint src_origin;
    uint ref_stride;
    uint ref_origin;
    int  pad_border;     // max negative offset allowed (<= border - 1)
    uint sbs_x;
    uint sbs_y;
    uint block_size;     // 16 for HME L0 (1/16 res), 32 for HME L1 (1/4 res)
    int  search_rx;
    int  search_ry;
    uint sub_sad;        // 1 = every other row (<< 1), 0 = all rows
    uint has_prev_mv;    // 0 for HME L0 (center=0,0), 1 for HME L1 (center=prev*2)
    uint tile_stride;
    uint use_tg_ref;
};

struct SvtSb64Params {
    uint width;
    uint height;
    uint src_stride;
    uint src_origin;
    uint ref_stride;
    uint ref_origin;
    int  pad_border;     // clamped to min(63, border - 1) matching SVT-AV1 pad_width = 63
    uint sbs_x;
    uint sbs_y;
    int  search_rx;
    int  search_ry;
    uint sub_sad;        // 1 = every other row (<< 1), 0 = all rows
    uint has_hme_center; // 1 = read center from hme_centers[], 0 = (0,0)
    int  hme_scale;      // 2 if from HME L1 (1/4 res), 4 if from HME L0 (1/16 res)
    uint tile_stride;
    uint use_tg_ref;
    uint ref_slot;       // index of this ref in [0..num_refs-1]
    uint num_refs;       // total refs in this frame
    uint ref_in_list;    // ref_index within L0/L1 (never prune ref_in_list == 0)
    uint hme_prune_pct;  // e.g. 80 -> prune ref if (sad - best)*100 > 80*best (0 = disabled)
};

// Raster-to-Z-order mapping matching SVT-AV1's z_to_raster[85] inverse:
//   raster 0      -> z 0
//   raster 1..4   -> z 1..4
//   raster 5..20  -> z_idx for 16x16 block (bx16, by16) = 5 + ((by16>>1)*2 + (bx16>>1))*4 + (by16&1)*2 + (bx16&1)
//   raster 21..84 -> z_idx for 8x8 block (bx8, by8)
inline uint svt_z_index_16x16(uint bx, uint by) {
    uint q32 = ((by >> 1) << 1) | (bx >> 1);
    uint q16 = ((by & 1u) << 1) | (bx & 1u);
    return 5u + (q32 << 2) + q16;
}

inline uint svt_z_index_8x8(uint bx, uint by) {
    uint q32 = ((by >> 2) << 1) | (bx >> 2);
    uint q16 = (((by >> 1) & 1u) << 1) | ((bx >> 1) & 1u);
    uint q8  = ((by & 1u) << 1) | (bx & 1u);
    return 21u + (q32 << 4) + (q16 << 2) + q8;
}

inline uint pack_svt_mv(int mvx, int mvy) {
    return (uint(ushort(short(mvy))) << 16) | uint(ushort(short(mvx)));
}

inline uint svt_hsum_half4(half4 v) {
    return uint(v.x) + uint(v.y) + uint(v.z) + uint(v.w);
}

inline uint svt_hsum_float4(float4 v) {
    return uint(v.x + v.y + v.z + v.w);
}

inline uint4 svt_simd_xor_u4(uint4 v, ushort mask) {
    return uint4(simd_shuffle_xor(v.x, mask),
                 simd_shuffle_xor(v.y, mask),
                 simd_shuffle_xor(v.z, mask),
                 simd_shuffle_xor(v.w, mask));
}

// ============================================================================
// Kernel 1: SVT-AV1 HME Level 0 (16x16 on 1/16 res) & Level 1 (32x32 on 1/4 res)
// Runs in exact-integer FP16 with padded border clamping + optional sub_sad (2x faster).
// ============================================================================

inline uint4 svt_hme_sad4_tg(threadgroup const half* tg_src,
                             threadgroup const half* tg_ref,
                             uint B, uint rows_eff, uint tile_stride, uint cy, uint cx)
{
    // Note: when sub_sad=1, tg_src stores only the even rows compactly (rows_eff = B/2),
    // while tg_ref stores all rows (stride = tile_stride) so candidate vertical step is 1!
    const uint row_step     = (rows_eff == B) ? 1u : 2u;
    const uint tile_stride4 = tile_stride >> 2;
    const uint cols4        = B >> 2;
    threadgroup const half4* src4_base = reinterpret_cast<threadgroup const half4*>(tg_src);
    threadgroup const half4* ref4_base = reinterpret_cast<threadgroup const half4*>(tg_ref) + (cx >> 2);

    float4 t0 = float4(0), t1 = float4(0), t2 = float4(0), t3 = float4(0);
    if (B == 16) {
        // cols4 = 4 -> 2 rows = 8 terms per half4 lane (max 2,040 <= 2,048 -> 100% exact!)
        for (uint rb = 0; rb < rows_eff; rb += 2) {
            half4 a0 = half4(0), a1 = half4(0), a2 = half4(0), a3 = half4(0);
            #pragma unroll
            for (uint dr = 0; dr < 2; ++dr) {
                uint r = rb + dr;
                threadgroup const half4* s_row = src4_base + r * 4;
                threadgroup const half4* r_row = ref4_base + (cy + r * row_step) * tile_stride4;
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
    } else {
        // B == 32: cols4 = 8 -> 1 row = 8 terms per half4 lane (max 2,040 <= 2,048 -> 100% exact!)
        for (uint r = 0; r < rows_eff; ++r) {
            half4 a0 = half4(0), a1 = half4(0), a2 = half4(0), a3 = half4(0);
            threadgroup const half4* s_row = src4_base + r * cols4;
            threadgroup const half4* r_row = ref4_base + (cy + r * row_step) * tile_stride4;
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
    }

    uint4 res = uint4(svt_hsum_float4(t0), svt_hsum_float4(t1),
                      svt_hsum_float4(t2), svt_hsum_float4(t3));
    return (row_step == 2u) ? (res << 1) : res;
}

kernel void svt_hme_search_u8(
    device const uchar*              src      [[buffer(0)]],
    device const uchar*              ref      [[buffer(1)]],
    device const MotionVectorResult* prev_mvs [[buffer(2)]],
    device MotionVectorResult*       out_mvs  [[buffer(3)]],
    constant SvtHmeParams&           params   [[buffer(4)]],
    threadgroup half*                tg_mem   [[threadgroup(0)]],
    uint tg_id     [[threadgroup_position_in_grid]],
    uint tid       [[thread_position_in_threadgroup]],
    uint tg_size   [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]])
{
    const uint num_sbs = params.sbs_x * params.sbs_y;
    if (tg_id >= num_sbs) return;

    const uint B        = params.block_size;
    const uint row_step = (params.sub_sad != 0u) ? 2u : 1u;
    const uint rows_eff = (params.sub_sad != 0u) ? (B >> 1) : B;

    const uint sb_y = tg_id / params.sbs_x;
    const uint sb_x = tg_id - sb_y * params.sbs_x;
    const int  org_x = int(sb_x * B);
    const int  org_y = int(sb_y * B);

    int center_x = 0;
    int center_y = 0;
    if (params.has_prev_mv != 0u) {
        MotionVectorResult pmv = prev_mvs[tg_id];
        center_x = int(pmv.mvx) * 2;
        center_y = int(pmv.mvy) * 2;
    }

    // Clamp search rectangle to valid padded reference range [-pad, width - 1]
    // ensuring every sample in [ref_x .. ref_x + B - 1] stays within [-border .. width + border - 1]
    const int min_x = -params.pad_border;
    const int min_y = -params.pad_border;
    const int max_x = int(params.width) + params.pad_border - int(B);
    const int max_y = int(params.height) + params.pad_border - int(B);

    const int ref_x0 = clamp(org_x + center_x - params.search_rx, min_x, max_x);
    const int ref_y0 = clamp(org_y + center_y - params.search_ry, min_y, max_y);
    const int ref_x1 = clamp(org_x + center_x + params.search_rx, min_x, max_x);
    const int ref_y1 = clamp(org_y + center_y + params.search_ry, min_y, max_y);

    const uint sw = uint(ref_x1 - ref_x0 + 1);
    const uint sh = uint(ref_y1 - ref_y0 + 1);

    threadgroup half* tg_src = tg_mem;
    threadgroup half* tg_ref = tg_mem + (rows_eff * B);
    threadgroup uint  tg_sads[8];
    threadgroup uint  tg_idxs[8];

    // 1. Load source block (only active rows when sub_sad=1)
    const uint src_elems = rows_eff * B;
    for (uint i = tid; i < src_elems; i += tg_size) {
        uint r = i / B;
        uint c = i - r * B;
        int  sy = org_y + int(r * row_step);
        int  sx = org_x + int(c);
        int  off = int(params.src_origin) + sy * int(params.src_stride) + sx;
        tg_src[i] = half(src[off]);
    }

    // 2. Load reference search tile into SRAM if budget permits
    const uint tile_w      = (sw - 1u) + B;
    const uint tile_h      = (sh - 1u) + B;
    const uint tile_stride = params.tile_stride;
    const bool use_tg_ref  = (params.use_tg_ref != 0u) && (tile_stride >= tile_w + 4u);

    if (use_tg_ref) {
        const uint load_elems = tile_stride * tile_h;
        for (uint i = tid; i < load_elems; i += tg_size) {
            uint r = i / tile_stride;
            uint c = i - r * tile_stride;
            half val = half(0);
            if (c < tile_w) {
                int ry  = ref_y0 + int(r);
                int rx  = ref_x0 + int(c);
                int off = int(params.ref_origin) + ry * int(params.ref_stride) + rx;
                val = half(ref[off]);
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

            uint4 s4 = svt_hme_sad4_tg(tg_src, tg_ref, B, rows_eff, tile_stride, cy, cx);
            if (is_better_mv(s4.x, base_ci + 0u, best_sad, best_idx)) { best_sad = s4.x; best_idx = base_ci + 0u; }
            if (cx + 1u < sw && is_better_mv(s4.y, base_ci + 1u, best_sad, best_idx)) { best_sad = s4.y; best_idx = base_ci + 1u; }
            if (cx + 2u < sw && is_better_mv(s4.z, base_ci + 2u, best_sad, best_idx)) { best_sad = s4.z; best_idx = base_ci + 2u; }
            if (cx + 3u < sw && is_better_mv(s4.w, base_ci + 3u, best_sad, best_idx)) { best_sad = s4.w; best_idx = base_ci + 3u; }
        }
    } else {
        for (uint g = tid; g < num_groups; g += tg_size) {
            uint cy      = g / groups_x;
            uint gx      = g - cy * groups_x;
            uint cx      = gx << 2;
            uint rem     = min(4u, sw - cx);
            int  ry_base = ref_y0 + int(cy);
            int  rx_base = ref_x0 + int(cx);

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint r = 0; r < rows_eff; ++r) {
                const uint s_off = r * B;
                int r_off = int(params.ref_origin) + (ry_base + int(r * row_step)) * int(params.ref_stride) + rx_base;
                for (uint c = 0; c < B; ++c) {
                    float sv = float(tg_src[s_off + c]);
                    s0 += abs(sv - float(ref[r_off + int(c) + 0]));
                    if (rem > 1u) s1 += abs(sv - float(ref[r_off + int(c) + 1]));
                    if (rem > 2u) s2 += abs(sv - float(ref[r_off + int(c) + 2]));
                    if (rem > 3u) s3 += abs(sv - float(ref[r_off + int(c) + 3]));
                }
            }
            uint u0 = uint(s0) << (row_step == 2u ? 1u : 0u);
            uint u1 = uint(s1) << (row_step == 2u ? 1u : 0u);
            uint u2 = uint(s2) << (row_step == 2u ? 1u : 0u);
            uint u3 = uint(s3) << (row_step == 2u ? 1u : 0u);
            uint base_ci = cy * sw + cx;
            if (is_better_mv(u0, base_ci + 0u, best_sad, best_idx)) { best_sad = u0; best_idx = base_ci + 0u; }
            if (rem > 1u && is_better_mv(u1, base_ci + 1u, best_sad, best_idx)) { best_sad = u1; best_idx = base_ci + 1u; }
            if (rem > 2u && is_better_mv(u2, base_ci + 2u, best_sad, best_idx)) { best_sad = u2; best_idx = base_ci + 2u; }
            if (rem > 3u && is_better_mv(u3, base_ci + 3u, best_sad, best_idx)) { best_sad = u3; best_idx = base_ci + 3u; }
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
        uint best_cy = final_idx / sw;
        uint best_cx = final_idx - best_cy * sw;
        int  mvx     = (ref_x0 + int(best_cx)) - org_x;
        int  mvy     = (ref_y0 + int(best_cy)) - org_y;
        out_mvs[tg_id] = MotionVectorResult{short(mvx), short(mvy), final_sad};
    }
}

// ============================================================================
// Kernel 2: SVT-AV1 64x64 85-Partition Open-Loop Full-Pel ME
//
// Outputs per (ref, sb):
//   - out_sads[sb * 85 + z_idx] : uint32_t best SAD (Z-order, SVT-AV1 layout)
//   - out_mvs [sb * 85 + z_idx] : uint32_t packed MV (mvy<<16 | (mvx&0xFFFF))
//   - out_meta[sb]              : uint4 { zz_sad, hme_sad, pack_svt_mv(sc_x, sc_y), 0 }
//
// Features:
//   - Evaluates (0,0) zero-MV SAD vs HME search center SAD (matches SVT check_00_center)
//   - Supports sub_sad=1 (4 rows per 8x8 -> 2x faster, exact SVT SUB_SAD_SEARCH scale!)
//   - Zero-barrier simd_shuffle_xor hierarchy: 8x8 -> 16x16 -> 32x32 -> 64x32 -> 64x64
//   - 4-way horizontal FP16 exact-integer sliding window inside threadgroup SRAM
// ============================================================================

constant uint kSvtStrips    = 4;
constant uint kSvtTgSize    = kSvtStrips * 64;  // 256 threads
constant uint kSvtPartCount = 85;

kernel void svt_me_sb64_multip_u8(
    device const uchar*              src         [[buffer(0)]],
    device const uchar*              ref         [[buffer(1)]],
    device const MotionVectorResult* hme_centers [[buffer(2)]],
    device uint*                     out_sads    [[buffer(3)]],  // num_sbs * 85
    device uint*                     out_mvs     [[buffer(4)]],  // num_sbs * 85
    device uint4*                    out_meta    [[buffer(5)]],  // num_sbs (zz_sad, hme_sad, packed_sc, 0)
    constant SvtSb64Params&          params      [[buffer(6)]],
    threadgroup half*                tg_mem      [[threadgroup(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]])
{
    const uint num_sbs = params.sbs_x * params.sbs_y;
    if (tg_id >= num_sbs) return;

    // GPU-side HME reference pruning (matches SVT-AV1 hme_prune_ref_and_adjust_sr):
    // If this non-primary ref (ref_in_list >= 1) already lost badly at HME vs the best ref
    // for this SB, skip the entire 85-partition 64x64 search on GPU!
    if (params.has_hme_center != 0u && params.ref_in_list >= 1u && params.hme_prune_pct > 0u) {
        const uint my_hme_sad = hme_centers[params.ref_slot * num_sbs + tg_id].sad;
        uint min_hme_sad = my_hme_sad;
        for (uint r = 0; r < params.num_refs; ++r) {
            min_hme_sad = min(min_hme_sad, hme_centers[r * num_sbs + tg_id].sad);
        }
        if ((my_hme_sad - min_hme_sad) * 100u > params.hme_prune_pct * min_hme_sad) {
            if (tid < kSvtPartCount) {
                const uint out_off = tg_id * kSvtPartCount + tid;
                out_sads[out_off]  = 0x7FFFFFFFu;
                out_mvs[out_off]   = 0u;
            }
            if (tid == 0u) {
                out_meta[tg_id] = uint4(0x7FFFFFFFu, 0x7FFFFFFFu, 0u, 0u);
            }
            return;
        }
    }

    const uint sb_y  = tg_id / params.sbs_x;
    const uint sb_x  = tg_id - sb_y * params.sbs_x;
    const int  org_x = int(sb_x * 64u);
    const int  org_y = int(sb_y * 64u);

    const uint row_step   = (params.sub_sad != 0u) ? 2u : 1u;
    const uint rows8_eff  = (params.sub_sad != 0u) ? 4u : 8u;
    const uint src_rows   = (params.sub_sad != 0u) ? 32u : 64u;
    const uint src_elems  = src_rows * 64u;  // 2048 halves (4 KiB) in sub_sad, 4096 (8 KiB) in full

    threadgroup half* tg_src = tg_mem;
    threadgroup half* tg_ref = tg_mem + src_elems;

    threadgroup uint4 tg_half64[2][kSvtStrips][2];
    threadgroup uint  tg_best_sad[kSvtStrips][kSvtPartCount];
    threadgroup uint  tg_best_idx[kSvtStrips][kSvtPartCount];
    threadgroup uint  tg_zz_part[8];
    threadgroup uint  tg_sc_part[8];
    threadgroup uint  tg_max8_zz[8];
    threadgroup uint  tg_max8_sc[8];
    threadgroup int   tg_center[2];
    threadgroup uint  tg_meta_vals[3]; // [0]=zz_sad, [1]=hme_sad, [2]=max_s8

    // 1. Cooperatively load source 64x64 block (compact even rows if sub_sad=1)
    for (uint i = tid; i < src_elems; i += kSvtTgSize) {
        uint r   = i >> 6;
        uint c   = i & 63u;
        int  off = int(params.src_origin) + (org_y + int(r * row_step)) * int(params.src_stride) + (org_x + int(c));
        tg_src[i] = half(src[off]);
    }

    // 2. Determine search center (HME center vs (0,0) check_00_center)
    int hme_x = 0;
    int hme_y = 0;
    if (params.has_hme_center != 0u) {
        MotionVectorResult h = hme_centers[params.ref_slot * num_sbs + tg_id];
        hme_x = int(h.mvx) * params.hme_scale;
        hme_y = int(h.mvy) * params.hme_scale;
    }

    const int min_x = -params.pad_border;
    const int min_y = -params.pad_border;
    const int max_x = int(params.width) + params.pad_border - 64;
    const int max_y = int(params.height) + params.pad_border - 64;
    hme_x = clamp(org_x + hme_x, min_x, max_x) - org_x;
    hme_y = clamp(org_y + hme_y, min_y, max_y) - org_y;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused single-pass (0,0) zz_sad, HME-center SAD, and per-8x8 max SAD across all 256 threads
    // (64 8x8 blocks x 4 adjacent lanes per block so each 8x8 SAD reduces via 2 SIMD shuffles,
    // eliminating the separate second global-memory pass and 2 barriers).
    const uint b64_w = min(64u, params.width  - uint(org_x));
    const uint b64_h = min(64u, params.height - uint(org_y));
    const uint blk8  = tid >> 2;          // 0..63
    const uint lane4 = tid & 3u;          // 0..3 within 8x8 block
    const uint bx8   = (blk8 & 7u) << 3;
    const uint by8   = (blk8 >> 3) << 3;
    const uint by8_e = (blk8 >> 3) * rows8_eff;
    const bool has_nz_hme = (hme_x != 0 || hme_y != 0);

    uint local_zz = 0u;
    uint local_sc = 0u;
    uint part8_zz = 0u;
    uint part8_sc = 0u;
    for (uint r = lane4; r < rows8_eff; r += 4u) {
        const uint r_px   = by8 + r * row_step;
        const uint s_base = (by8_e + r) * 64u + bx8;
        const int  ry0    = org_y + int(r_px);
        const int  rx0    = org_x + int(bx8);
        const int  off0   = int(params.ref_origin) + ry0 * int(params.ref_stride) + rx0;
        const int  off1   = int(params.ref_origin) + (ry0 + hme_y) * int(params.ref_stride) + (rx0 + hme_x);
        const bool row_vis = (r_px < b64_h);
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            const int  sv = int(tg_src[s_base + c]);
            const uint d0 = uint(abs(sv - int(ref[off0 + int(c)])));
            part8_zz += d0;
            const bool vis = row_vis && (bx8 + c < b64_w);
            if (vis) local_zz += d0;
            if (has_nz_hme) {
                const uint d1 = uint(abs(sv - int(ref[off1 + int(c)])));
                part8_sc += d1;
                if (vis) local_sc += d1;
            }
        }
    }
    // Reduce each 8x8 block's 4 lane slices inside the SIMD-group (zero TG memory)
    part8_zz += simd_shuffle_xor(part8_zz, 1);
    part8_zz += simd_shuffle_xor(part8_zz, 2);
    if (has_nz_hme) {
        part8_sc += simd_shuffle_xor(part8_sc, 1);
        part8_sc += simd_shuffle_xor(part8_sc, 2);
    } else {
        part8_sc = part8_zz;
    }
    const uint w_zz   = simd_sum(local_zz);
    const uint w_sc   = simd_sum(local_sc);
    const uint w_m8zz = simd_max(part8_zz);
    const uint w_m8sc = simd_max(part8_sc);
    if ((tid & 31u) == 0u) {
        const uint sg   = tid >> 5;
        tg_zz_part[sg]  = w_zz;
        tg_sc_part[sg]  = w_sc;
        tg_max8_zz[sg]  = w_m8zz;
        tg_max8_sc[sg]  = w_m8sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint tot_zz = 0u, tot_sc = 0u;
        uint m8_zz  = 0u, m8_sc  = 0u;
        #pragma unroll
        for (uint g = 0; g < 8; ++g) {
            tot_zz += tg_zz_part[g];
            tot_sc += tg_sc_part[g];
            m8_zz   = max(m8_zz, tg_max8_zz[g]);
            m8_sc   = max(m8_sc, tg_max8_sc[g]);
        }
        if (row_step == 2u) {
            tot_zz <<= 1;
            tot_sc <<= 1;
            m8_zz  <<= 1;
            m8_sc  <<= 1;
        }
        const uint area = max(1u, b64_w * b64_h);
        if (area < 4096u) {
            tot_zz = (tot_zz * 4096u) / area;
            tot_sc = (tot_sc * 4096u) / area;
        }
        if (!has_nz_hme) {
            tot_sc = tot_zz;
            m8_sc  = m8_zz;
        }
        if (tot_zz <= tot_sc) {
            tg_center[0]    = 0;
            tg_center[1]    = 0;
            tg_meta_vals[1] = tot_zz;
            tg_meta_vals[2] = m8_zz;
        } else {
            tg_center[0]    = hme_x;
            tg_center[1]    = hme_y;
            tg_meta_vals[1] = tot_sc;
            tg_meta_vals[2] = m8_sc;
        }
        tg_meta_vals[0] = tot_zz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int  sc_x   = tg_center[0];
    const int  sc_y   = tg_center[1];
    const uint max_s8 = tg_meta_vals[2];
    int eff_rx = params.search_rx;
    int eff_ry = params.search_ry;
    if (max_s8 < 48u) {
        eff_rx = 0;
        eff_ry = 0;
    } else if (max_s8 < 224u) {
        eff_rx = min(eff_rx, 4);
        eff_ry = min(eff_ry, 2);
    } else if (max_s8 < 448u) {
        eff_rx = min(eff_rx, 8);
        eff_ry = min(eff_ry, 4);
    }

    // 3. Clamp search window around chosen center (sc_x, sc_y)
    const int ref_x0 = clamp(org_x + sc_x - eff_rx, min_x, max_x);
    const int ref_y0 = clamp(org_y + sc_y - eff_ry, min_y, max_y);
    const int ref_x1 = clamp(org_x + sc_x + eff_rx, min_x, max_x);
    const int ref_y1 = clamp(org_y + sc_y + eff_ry, min_y, max_y);

    const uint sw = uint(ref_x1 - ref_x0 + 1);
    const uint sh = uint(ref_y1 - ref_y0 + 1);

    const uint tile_w      = (sw - 1u) + 64u;
    const uint tile_h      = (sh - 1u) + 64u;
    const uint tile_stride = params.tile_stride;
    const bool use_tg_ref  = (params.use_tg_ref != 0u) && (tile_stride >= tile_w + 4u);

    if (use_tg_ref) {
        const uint load_elems = tile_stride * tile_h;
        for (uint i = tid; i < load_elems; i += kSvtTgSize) {
            uint r = i / tile_stride;
            uint c = i - r * tile_stride;
            half val = half(0);
            if (c < tile_w) {
                int off = int(params.ref_origin) + (ref_y0 + int(r)) * int(params.ref_stride) + (ref_x0 + int(c));
                val = half(ref[off]);
            }
            tg_ref[i] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint strip   = tid >> 6;     // 0..3
    const uint sub     = tid & 63u;    // 0..63 (one 8x8 block inside 64x64 SB, raster order)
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
    const uint num_rounds = (num_groups + kSvtStrips - 1u) / kSvtStrips;

    const uint tile_stride4 = tile_stride >> 2;
    threadgroup const half4* src4_base = reinterpret_cast<threadgroup const half4*>(tg_src);
    threadgroup const half4* ref4_base = reinterpret_cast<threadgroup const half4*>(tg_ref);

    for (uint round = 0; round < num_rounds; ++round) {
        const uint g       = round * kSvtStrips + strip;
        const bool valid_g = (g < num_groups);

        uint4 s8 = uint4(0);
        uint  cy = 0, cx = 0, base_ci = 0;

        if (valid_g) {
            cy      = g / groups_x;
            uint gx = g - cy * groups_x;
            cx      = gx << 2;
            base_ci = cy * sw + cx;

            const uint s_base_y_eff = by * rows8_eff;  // 4*by if sub_sad else 8*by
            const uint s_base_y_px  = by << 3;         // 8*by in full pixel coords
            const uint s_base_x     = bx << 3;

            if (use_tg_ref) {
                half4 a0 = half4(0), a1 = half4(0), a2 = half4(0), a3 = half4(0);
                half4 b0 = half4(0), b1 = half4(0), b2 = half4(0), b3 = half4(0);
                const uint r_x4 = (cx + s_base_x) >> 2;
                const uint s_x4 = s_base_x >> 2;

                if (rows8_eff == 4u) {
                    // SUB_SAD_SEARCH: 4 rows per 8x8 -> 2x faster, max 4*255 = 1,020 <= 2,048!
                    #pragma unroll
                    for (uint r = 0; r < 4; ++r) {
                        threadgroup const half4* s_row = src4_base + (s_base_y_eff + r) * 16 + s_x4;
                        threadgroup const half4* r_row = ref4_base + (cy + s_base_y_px + (r << 1)) * tile_stride4 + r_x4;
                        half4 r0 = r_row[0], r1 = r_row[1], r2 = r_row[2];
                        half4 sv0 = s_row[0], sv1 = s_row[1];
                        a0 += abs(sv0 - r0);
                        a1 += abs(sv0 - half4(r0.yzw, r1.x));
                        a2 += abs(sv0 - half4(r0.zw,  r1.xy));
                        a3 += abs(sv0 - half4(r0.w,   r1.xyz));
                        b0 += abs(sv1 - r1);
                        b1 += abs(sv1 - half4(r1.yzw, r2.x));
                        b2 += abs(sv1 - half4(r1.zw,  r2.xy));
                        b3 += abs(sv1 - half4(r1.w,   r2.xyz));
                    }
                    s8 = uint4(svt_hsum_half4(a0) + svt_hsum_half4(b0),
                               svt_hsum_half4(a1) + svt_hsum_half4(b1),
                               svt_hsum_half4(a2) + svt_hsum_half4(b2),
                               svt_hsum_half4(a3) + svt_hsum_half4(b3)) << 1;
                } else {
                    #pragma unroll
                    for (uint r = 0; r < 8; ++r) {
                        threadgroup const half4* s_row = src4_base + (s_base_y_eff + r) * 16 + s_x4;
                        threadgroup const half4* r_row = ref4_base + (cy + s_base_y_px + r) * tile_stride4 + r_x4;
                        half4 r0 = r_row[0], r1 = r_row[1], r2 = r_row[2];
                        half4 sv0 = s_row[0], sv1 = s_row[1];
                        a0 += abs(sv0 - r0);
                        a1 += abs(sv0 - half4(r0.yzw, r1.x));
                        a2 += abs(sv0 - half4(r0.zw,  r1.xy));
                        a3 += abs(sv0 - half4(r0.w,   r1.xyz));
                        b0 += abs(sv1 - r1);
                        b1 += abs(sv1 - half4(r1.yzw, r2.x));
                        b2 += abs(sv1 - half4(r1.zw,  r2.xy));
                        b3 += abs(sv1 - half4(r1.w,   r2.xyz));
                    }
                    s8 = uint4(svt_hsum_half4(a0) + svt_hsum_half4(b0),
                               svt_hsum_half4(a1) + svt_hsum_half4(b1),
                               svt_hsum_half4(a2) + svt_hsum_half4(b2),
                               svt_hsum_half4(a3) + svt_hsum_half4(b3));
                }
            } else {
                const int  r_base_y = ref_y0 + int(cy + s_base_y_px);
                const int  r_base_x = ref_x0 + int(cx + s_base_x);
                const uint rem = min(4u, sw - cx);
                for (uint r = 0; r < rows8_eff; ++r) {
                    const uint s_off = (s_base_y_eff + r) * 64u + s_base_x;
                    int r_off = int(params.ref_origin) + (r_base_y + int(r * row_step)) * int(params.ref_stride) + r_base_x;
                    for (uint c = 0; c < 8; ++c) {
                        uint sv = uint(tg_src[s_off + c]);
                        s8.x += uint(absdiff(sv, uint(ref[r_off + int(c) + 0])));
                        if (rem > 1u) s8.y += uint(absdiff(sv, uint(ref[r_off + int(c) + 1])));
                        if (rem > 2u) s8.z += uint(absdiff(sv, uint(ref[r_off + int(c) + 2])));
                        if (rem > 3u) s8.w += uint(absdiff(sv, uint(ref[r_off + int(c) + 3])));
                    }
                }
                if (row_step == 2u) s8 <<= 1;
            }

            if (is_better_mv(s8.x, base_ci + 0u, b8_sad, b8_idx)) { b8_sad = s8.x; b8_idx = base_ci + 0u; }
            if (cx + 1u < sw && is_better_mv(s8.y, base_ci + 1u, b8_sad, b8_idx)) { b8_sad = s8.y; b8_idx = base_ci + 1u; }
            if (cx + 2u < sw && is_better_mv(s8.z, base_ci + 2u, b8_sad, b8_idx)) { b8_sad = s8.z; b8_idx = base_ci + 2u; }
            if (cx + 3u < sw && is_better_mv(s8.w, base_ci + 3u, b8_sad, b8_idx)) { b8_sad = s8.w; b8_idx = base_ci + 3u; }
        }

        uint4 s16 = s8 + svt_simd_xor_u4(s8, 1);
        s16      += svt_simd_xor_u4(s16, 8);
        if (valid_g && is_16_leader) {
            if (is_better_mv(s16.x, base_ci + 0u, b16_sad, b16_idx)) { b16_sad = s16.x; b16_idx = base_ci + 0u; }
            if (cx + 1u < sw && is_better_mv(s16.y, base_ci + 1u, b16_sad, b16_idx)) { b16_sad = s16.y; b16_idx = base_ci + 1u; }
            if (cx + 2u < sw && is_better_mv(s16.z, base_ci + 2u, b16_sad, b16_idx)) { b16_sad = s16.z; b16_idx = base_ci + 2u; }
            if (cx + 3u < sw && is_better_mv(s16.w, base_ci + 3u, b16_sad, b16_idx)) { b16_sad = s16.w; b16_idx = base_ci + 3u; }
        }

        uint4 s32 = s16 + svt_simd_xor_u4(s16, 2);
        s32      += svt_simd_xor_u4(s32, 16);
        if (valid_g && is_32_leader) {
            if (is_better_mv(s32.x, base_ci + 0u, b32_sad, b32_idx)) { b32_sad = s32.x; b32_idx = base_ci + 0u; }
            if (cx + 1u < sw && is_better_mv(s32.y, base_ci + 1u, b32_sad, b32_idx)) { b32_sad = s32.y; b32_idx = base_ci + 1u; }
            if (cx + 2u < sw && is_better_mv(s32.z, base_ci + 2u, b32_sad, b32_idx)) { b32_sad = s32.z; b32_idx = base_ci + 2u; }
            if (cx + 3u < sw && is_better_mv(s32.w, base_ci + 3u, b32_sad, b32_idx)) { b32_sad = s32.w; b32_idx = base_ci + 3u; }
        }

        const uint bbuf = round & 1u;
        uint4 s64_half  = s32 + svt_simd_xor_u4(s32, 4);
        if ((sub & 31u) == 0u) {
            tg_half64[bbuf][strip][half_id] = s64_half;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_g && sub == 0u) {
            uint4 s64 = tg_half64[bbuf][strip][0] + tg_half64[bbuf][strip][1];
            if (is_better_mv(s64.x, base_ci + 0u, b64_sad, b64_idx)) { b64_sad = s64.x; b64_idx = base_ci + 0u; }
            if (cx + 1u < sw && is_better_mv(s64.y, base_ci + 1u, b64_sad, b64_idx)) { b64_sad = s64.y; b64_idx = base_ci + 1u; }
            if (cx + 2u < sw && is_better_mv(s64.z, base_ci + 2u, b64_sad, b64_idx)) { b64_sad = s64.z; b64_idx = base_ci + 2u; }
            if (cx + 3u < sw && is_better_mv(s64.w, base_ci + 3u, b64_sad, b64_idx)) { b64_sad = s64.w; b64_idx = base_ci + 3u; }
        }
    }

    // Store directly in SVT-AV1's exact Z-order indices [0..84]!
    const uint z8 = svt_z_index_8x8(bx, by);
    tg_best_sad[strip][z8] = b8_sad;
    tg_best_idx[strip][z8] = b8_idx;

    if (is_16_leader) {
        const uint z16 = svt_z_index_16x16(bx >> 1, by >> 1);
        tg_best_sad[strip][z16] = b16_sad;
        tg_best_idx[strip][z16] = b16_idx;
    }
    if (is_32_leader) {
        const uint z32 = 1u + (by >> 2) * 2u + (bx >> 2);
        tg_best_sad[strip][z32] = b32_sad;
        tg_best_idx[strip][z32] = b32_idx;
    }
    if (sub == 0u) {
        tg_best_sad[strip][0u] = b64_sad;
        tg_best_idx[strip][0u] = b64_idx;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < kSvtPartCount) {
        uint best_sad = tg_best_sad[0][tid];
        uint best_idx = tg_best_idx[0][tid];
        #pragma unroll
        for (uint s = 1; s < kSvtStrips; ++s) {
            if (is_better_mv(tg_best_sad[s][tid], tg_best_idx[s][tid], best_sad, best_idx)) {
                best_sad = tg_best_sad[s][tid];
                best_idx = tg_best_idx[s][tid];
            }
        }

        uint best_cy = best_idx / sw;
        uint best_cx = best_idx - best_cy * sw;
        int  mvx     = (ref_x0 + int(best_cx)) - org_x;
        int  mvy     = (ref_y0 + int(best_cy)) - org_y;

        const uint out_off = tg_id * kSvtPartCount + tid;
        out_sads[out_off]  = best_sad;
        out_mvs[out_off]   = pack_svt_mv(mvx, mvy);
    }

    if (tid == 0u) {
        out_meta[tg_id] = uint4(tg_meta_vals[0], tg_meta_vals[1], pack_svt_mv(sc_x, sc_y), 0u);
    }
}
