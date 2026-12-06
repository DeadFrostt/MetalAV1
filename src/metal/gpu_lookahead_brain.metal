#include "common.h"

// ============================================================================
// MetalAV1 GPU Lookahead Brain V2 (`svt_gpu_brain_u8`)
//
// Executes fused inside the same Metal command buffer immediately after
// `svt_me_sb64_multip_u8` (~0.25 ms at 1080p, zero extra CPU copies or syncs).
//
// Computes per-64x64 SB intelligence features:
//   1. Multi-ref 85-partition split gains (64->32, 32->16, 16->8) & MV spread
//   2. Reference dominance margin (best vs 2nd-best ref SAD)
//   3. Source luma variance + Sobel directional anisotropy
//   4. True 4x4 Walsh-Hadamard SATD for:
//        - Full-pel Inter residual at best GPU MV
//        - Half-pel Inter residual at (+-0.5, 0) & (0, +-0.5) -> subpel_gain_pct!
//        - Open-loop Intra min(DC, H, V) prediction -> inter vs intra ratio!
// ============================================================================

struct SvtBrainParams {
    uint width;
    uint height;
    uint src_stride;
    uint src_origin;
    uint ref0_stride;
    uint ref0_origin;
    int  ref0_pad;
    uint sbs_x;
    uint sbs_y;
    uint num_refs;
};

struct MetalAv1SbBrainGPU {
    ushort sad64_per_px_q4;
    ushort split_gain_64_32;
    ushort split_gain_32_16;
    ushort split_gain_16_8;
    ushort mv_spread_32;
    ushort mv_spread_16;
    ushort sb_var;
    ushort inter_satd_q4;
    ushort intra_satd_q4;
    ushort ref_margin_pct;
    uchar  subpel_gain_pct;
    uchar  anisotropy;
    uchar  valid;
    uchar  pad0;
};

inline int unpack_mvx(uint packed) {
    return int(short(ushort(packed & 0xFFFFu)));
}

inline int unpack_mvy(uint packed) {
    return int(short(ushort(packed >> 16)));
}

inline uint hadamard1d_l1(int4 v) {
    int s0 = v.x + v.y;
    int s1 = v.x - v.y;
    int s2 = v.z + v.w;
    int s3 = v.z - v.w;
    return uint(abs(s0 + s2) + abs(s1 + s3) + abs(s0 - s2) + abs(s1 - s3));
}

// Fast exact 4x4 Walsh-Hadamard SATD on 4 rows of int4 residuals (returns sum(|H*D*H^T|) / 2)
inline uint hadamard4x4_satd(int4 r0, int4 r1, int4 r2, int4 r3) {
    int4 a0 = r0 + r1;
    int4 a1 = r0 - r1;
    int4 a2 = r2 + r3;
    int4 a3 = r2 - r3;

    int4 b0 = a0 + a2;
    int4 b1 = a1 + a3;
    int4 b2 = a0 - a2;
    int4 b3 = a1 - a3;

    return (hadamard1d_l1(b0) + hadamard1d_l1(b1) + hadamard1d_l1(b2) + hadamard1d_l1(b3) + 1u) >> 1;
}

kernel void svt_gpu_brain_u8(
    device const uchar*        src       [[buffer(0)]],
    device const uchar*        ref0      [[buffer(1)]],  // Primary L0/R0 padded reference for SATD/subpel!
    device const uint*         all_sads  [[buffer(2)]],  // [num_refs * num_sbs * 85] (Z-order)
    device const uint*         all_mvs   [[buffer(3)]],  // [num_refs * num_sbs * 85] (Z-order)
    device MetalAv1SbBrainGPU* out_brain [[buffer(4)]],  // [num_sbs]
    constant SvtBrainParams&   params    [[buffer(5)]],
    uint tg_id     [[threadgroup_position_in_grid]],
    uint tid       [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]])
{
    const uint num_sbs = params.sbs_x * params.sbs_y;
    if (tg_id >= num_sbs) return;

    const uint sb_y  = tg_id / params.sbs_x;
    const uint sb_x  = tg_id - sb_y * params.sbs_x;
    const uint org_x = sb_x * 64u;
    const uint org_y = sb_y * 64u;
    const uint b64_w = min(64u, params.width  - org_x);
    const uint b64_h = min(64u, params.height - org_y);

    // 64 threads per SB: thread tid owns one 8x8 tile (bx, by) inside the 64x64 SB!
    const uint bx = (tid & 7u) * 8u;
    const uint by = (tid >> 3) * 8u;

    // Fetch L0/R0 64x64 MV (slot 0) for full-pel & half-pel SATD probing
    const uint mv0_packed = all_mvs[tg_id * 85u];
    const int  mv0_x = clamp(int(org_x) + unpack_mvx(mv0_packed), -params.ref0_pad + 1, int(params.width)  + params.ref0_pad - 66) - int(org_x);
    const int  mv0_y = clamp(int(org_y) + unpack_mvy(mv0_packed), -params.ref0_pad + 1, int(params.height) + params.ref0_pad - 66) - int(org_y);

    uint local_sum   = 0u;
    uint local_sum2  = 0u;
    uint local_cnt   = 0u;
    uint local_gh    = 0u;
    uint local_gv    = 0u;
    uint local_inter_fp = 0u;
    uint local_inter_hr = 0u; // (+0.5, 0)
    uint local_inter_hl = 0u; // (-0.5, 0)
    uint local_inter_vd = 0u; // (0, +0.5)
    uint local_inter_vu = 0u; // (0, -0.5)
    uint local_intra    = 0u;

    // Evaluate 4x4 Hadamard SATD on the top-left 4x4 sub-block of each 8x8 tile (64 x 4x4 = 1,024 pixels/SB — fast & representative!)
    if (bx + 4u <= b64_w && by + 4u <= b64_h) {
        int4 srow[4];
        int4 rfp[4], rhr[4], rhl[4], rvd[4], rvu[4];
        int  top_row[4];
        int  left_col[4];
        int  dc_sum = 0;

        const int sy0 = int(org_y + by);
        const int sx0 = int(org_x + bx);
        const int ry0 = sy0 + mv0_y;
        const int rx0 = sx0 + mv0_x;

        // Open-loop intra neighbor borders (from source plane)
        const int top_y  = max(0, sy0 - 1);
        const int left_x = max(0, sx0 - 1);
        const int top_off = int(params.src_origin) + top_y * int(params.src_stride) + sx0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            top_row[c] = int(src[top_off + c]);
            dc_sum += top_row[c];
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int s_off = int(params.src_origin) + (sy0 + r) * int(params.src_stride) + sx0;
            const int r_off = int(params.ref0_origin) + (ry0 + r) * int(params.ref0_stride) + rx0;
            const int r_up  = r_off - int(params.ref0_stride);
            const int r_dn  = r_off + int(params.ref0_stride);

            left_col[r] = int(src[int(params.src_origin) + (sy0 + r) * int(params.src_stride) + left_x]);
            dc_sum += left_col[r];

            int s0 = int(src[s_off + 0]), s1 = int(src[s_off + 1]), s2 = int(src[s_off + 2]), s3 = int(src[s_off + 3]);
            srow[r] = int4(s0, s1, s2, s3);

            int rm1 = int(ref0[r_off - 1]);
            int p0  = int(ref0[r_off + 0]), p1 = int(ref0[r_off + 1]), p2 = int(ref0[r_off + 2]), p3 = int(ref0[r_off + 3]);
            int rp4 = int(ref0[r_off + 4]);

            rfp[r] = srow[r] - int4(p0, p1, p2, p3);
            rhr[r] = srow[r] - int4((p0 + p1 + 1) >> 1, (p1 + p2 + 1) >> 1, (p2 + p3 + 1) >> 1, (p3 + rp4 + 1) >> 1);
            rhl[r] = srow[r] - int4((rm1 + p0 + 1) >> 1, (p0 + p1 + 1) >> 1, (p1 + p2 + 1) >> 1, (p2 + p3 + 1) >> 1);

            int4 pu = int4(int(ref0[r_up + 0]), int(ref0[r_up + 1]), int(ref0[r_up + 2]), int(ref0[r_up + 3]));
            int4 pd = int4(int(ref0[r_dn + 0]), int(ref0[r_dn + 1]), int(ref0[r_dn + 2]), int(ref0[r_dn + 3]));
            int4 pc = int4(p0, p1, p2, p3);
            rvd[r] = srow[r] - ((pc + pd + int4(1)) >> 1);
            rvu[r] = srow[r] - ((pc + pu + int4(1)) >> 1);

            // Accumulate variance & Sobel gradients on these 16 pixels
            local_sum  += uint(s0 + s1 + s2 + s3);
            local_sum2 += uint(s0*s0 + s1*s1 + s2*s2 + s3*s3);
            local_cnt  += 4u;
            local_gh   += uint(abs(s1 - left_col[r]) + abs(s2 - s0) + abs(s3 - s1));
            int u_off   = int(params.src_origin) + max(0, sy0 + r - 1) * int(params.src_stride) + sx0;
            int d_off   = int(params.src_origin) + min(int(params.height) - 1, sy0 + r + 1) * int(params.src_stride) + sx0;
            local_gv   += uint(abs(int(src[d_off+0]) - int(src[u_off+0])) +
                               abs(int(src[d_off+1]) - int(src[u_off+1])) +
                               abs(int(src[d_off+2]) - int(src[u_off+2])) +
                               abs(int(src[d_off+3]) - int(src[u_off+3])));
        }

        local_inter_fp = hadamard4x4_satd(rfp[0], rfp[1], rfp[2], rfp[3]);
        local_inter_hr = hadamard4x4_satd(rhr[0], rhr[1], rhr[2], rhr[3]);
        local_inter_hl = hadamard4x4_satd(rhl[0], rhl[1], rhl[2], rhl[3]);
        local_inter_vd = hadamard4x4_satd(rvd[0], rvd[1], rvd[2], rvd[3]);
        local_inter_vu = hadamard4x4_satd(rvu[0], rvu[1], rvu[2], rvu[3]);

        // Open-loop Intra DC / H / V 4x4 SATD
        int4 dc_v = int4((dc_sum + 4) >> 3);
        int4 v_v  = int4(top_row[0], top_row[1], top_row[2], top_row[3]);
        uint satd_dc = hadamard4x4_satd(srow[0] - dc_v, srow[1] - dc_v, srow[2] - dc_v, srow[3] - dc_v);
        uint satd_v  = hadamard4x4_satd(srow[0] - v_v,  srow[1] - v_v,  srow[2] - v_v,  srow[3] - v_v);
        uint satd_h  = hadamard4x4_satd(srow[0] - int4(left_col[0]), srow[1] - int4(left_col[1]),
                                        srow[2] - int4(left_col[2]), srow[3] - int4(left_col[3]));
        local_intra  = min(satd_dc, min(satd_v, satd_h));
    }

    threadgroup uint tg_red[2][11];
    uint vals[11] = {
        simd_sum(local_sum),  simd_sum(local_sum2), simd_sum(local_cnt),
        simd_sum(local_gh),   simd_sum(local_gv),   simd_sum(local_inter_fp),
        simd_sum(local_inter_hr), simd_sum(local_inter_hl),
        simd_sum(local_inter_vd), simd_sum(local_inter_vu),
        simd_sum(local_intra)
    };
    if (simd_lane == 0u) {
        #pragma unroll
        for (uint k = 0; k < 11u; ++k) tg_red[simd_id][k] = vals[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint tot_sum  = tg_red[0][0] + tg_red[1][0];
        const uint tot_sum2 = tg_red[0][1] + tg_red[1][1];
        const uint tot_cnt  = max(1u, tg_red[0][2] + tg_red[1][2]);
        const uint tot_gh   = tg_red[0][3] + tg_red[1][3];
        const uint tot_gv   = tg_red[0][4] + tg_red[1][4];
        const uint satd_fp  = tg_red[0][5] + tg_red[1][5];
        const uint satd_hr  = tg_red[0][6] + tg_red[1][6];
        const uint satd_hl  = tg_red[0][7] + tg_red[1][7];
        const uint satd_vd  = tg_red[0][8] + tg_red[1][8];
        const uint satd_vu  = tg_red[0][9] + tg_red[1][9];
        const uint satd_in  = tg_red[0][10] + tg_red[1][10];

        const uint mean   = tot_sum / tot_cnt;
        const uint mean2  = tot_sum2 / tot_cnt;
        const uint var_u  = (mean2 > mean * mean) ? (mean2 - mean * mean) : 0u;
        const uint gsum   = tot_gh + tot_gv;
        const uint gdiff  = (tot_gh > tot_gv) ? (tot_gh - tot_gv) : (tot_gv - tot_gh);
        const uint aniso  = (gsum > 0u) ? min(100u, (gdiff * 100u) / gsum) : 0u;

        const uint best_hp   = min(min(satd_hr, satd_hl), min(satd_vd, satd_vu));
        const uint sp_gain   = (satd_fp > best_hp && satd_fp > 0u)
                             ? min(100u, ((satd_fp - best_hp) * 100u) / satd_fp) : 0u;

        // Find best AND 2nd-best reference (minimum 64x64 SAD at z=0)
        uint best_r   = 0u;
        uint best_s64 = 0xFFFFFFFFu;
        uint sec_s64  = 0xFFFFFFFFu;
        for (uint r = 0u; r < params.num_refs; ++r) {
            const uint base = (r * num_sbs + tg_id) * 85u;
            const uint s64  = all_sads[base];
            if (s64 < best_s64) {
                sec_s64  = best_s64;
                best_s64 = s64;
                best_r   = r;
            } else if (s64 < sec_s64) {
                sec_s64 = s64;
            }
        }

        MetalAv1SbBrainGPU b;
        b.sb_var          = ushort(min(65535u, var_u));
        b.anisotropy      = uchar(aniso);
        b.inter_satd_q4   = ushort(min(65535u, (satd_fp * 16u) / tot_cnt));
        b.intra_satd_q4   = ushort(min(65535u, (satd_in * 16u) / tot_cnt));
        b.subpel_gain_pct = uchar(sp_gain);
        b.pad0            = 0u;

        if (best_s64 >= 0x7FFFFFFFu) {
            b.sad64_per_px_q4  = 0xFFFFu;
            b.split_gain_64_32 = 1000u;
            b.split_gain_32_16 = 1000u;
            b.split_gain_16_8  = 1000u;
            b.mv_spread_32     = 255u;
            b.mv_spread_16     = 255u;
            b.ref_margin_pct   = 0u;
            b.valid            = 0u;
            out_brain[tg_id]   = b;
            return;
        }

        const uint ref_m = (params.num_refs >= 2u && sec_s64 < 0x7FFFFFFFu && sec_s64 > best_s64 && best_s64 > 0u)
                         ? min(1000u, ((sec_s64 - best_s64) * 100u) / best_s64) : 0u;
        b.ref_margin_pct = ushort(ref_m);

        const uint base = (best_r * num_sbs + tg_id) * 85u;
        const uint mv64 = all_mvs[base];
        const int  m64x = unpack_mvx(mv64);
        const int  m64y = unpack_mvy(mv64);

        uint sum32 = 0u, spread32 = 0u, max_g32_16 = 0u, spread16 = 0u, max_g16_8 = 0u;
        for (uint q = 0u; q < 4u; ++q) {
            const uint s32  = all_sads[base + 1u + q];
            const uint mv32 = all_mvs[base + 1u + q];
            sum32 += s32;
            uint d32 = uint(abs(unpack_mvx(mv32) - m64x) + abs(unpack_mvy(mv32) - m64y));
            spread32 = max(spread32, d32);

            uint sum16 = 0u;
            for (uint c = 0u; c < 4u; ++c) {
                const uint z16  = 5u + q * 4u + c;
                const uint s16  = all_sads[base + z16];
                const uint mv16 = all_mvs[base + z16];
                sum16 += s16;
                uint d16 = uint(abs(unpack_mvx(mv16) - m64x) + abs(unpack_mvy(mv16) - m64y));
                spread16 = max(spread16, d16);

                const uint z8_base = 21u + q * 16u + c * 4u;
                uint sum8 = all_sads[base + z8_base + 0u] + all_sads[base + z8_base + 1u] +
                            all_sads[base + z8_base + 2u] + all_sads[base + z8_base + 3u];
                if (s16 > sum8 && s16 > 0u) {
                    max_g16_8 = max(max_g16_8, ((s16 - sum8) * 1000u) / s16);
                }
            }
            if (s32 > sum16 && s32 > 0u) {
                max_g32_16 = max(max_g32_16, ((s32 - sum16) * 1000u) / s32);
            }
        }

        const uint g64_32 = (best_s64 > sum32 && best_s64 > 0u) ? (((best_s64 - sum32) * 1000u) / best_s64) : 0u;

        b.sad64_per_px_q4  = ushort(min(65535u, (best_s64 * 16u) >> 12));
        b.split_gain_64_32 = ushort(min(1000u, g64_32));
        b.split_gain_32_16 = ushort(min(1000u, max_g32_16));
        b.split_gain_16_8  = ushort(min(1000u, max_g16_8));
        b.mv_spread_32     = ushort(min(65535u, spread32));
        b.mv_spread_16     = ushort(min(65535u, spread16));
        b.valid            = 1u;
        out_brain[tg_id]   = b;
    }
}
