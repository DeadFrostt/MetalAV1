// MetalAV1 GPU reconstruction core (Step 3 / milestone 1 of the GPU-resident fast lane).
//
// Batched, normative AV1 inverse transform + reconstruction:
//     dst[x,y] = clip_bd(pred[x,y] + check_range(inv_txfm2d(coeff)[x,y]))
//
// The 1-D butterflies come from av1_inv_txfm_1d.h, which tools/gen_metal_inv_txfm.py
// generates mechanically from upstream SVT-AV1 inv_transforms.c, so the GPU executes the
// exact same integer arithmetic (rounding, per-stage clamping, rectangular sqrt2 scaling,
// flips, 64-point zero-out remap) as the normative C reference that every conformant
// decoder (dav1d, libaom) matches. Correctness is enforced by tests/test_recon.cpp against
// both SVT-AV1's C reference and the dav1d NEON kernel SVT-AV1 ships on aarch64.
//
// Dispatch layout: one dispatch = one TxSize, any mix of TxTypes. Each threadgroup holds
// `blocks_per_tg` blocks; each block gets `threads_per_block` = max(w, h) threads.
// Row pass (thread = row) -> threadgroup barrier -> column pass (thread = column).
#include <metal_stdlib>
#include "av1_inv_txfm_1d.h"

using namespace metal;

struct InvTxfmParams {
    uint tx_size;
    uint num_blocks;
    uint pred_stride;
    uint dst_stride;
    uint bd;
    uint blocks_per_tg;
    uint threads_per_block;
    uint pad;
};

struct InvTxfmBlock {
    uint x;             // pixel x of the transform block in pred/dst planes
    uint y;             // pixel y
    uint tx_type;       // AV1 TxType (0..15)
    uint coeff_offset;  // int32 element offset of this block's coefficients
};

// TxSize order matches SVT-AV1 / AV1 spec (TX_4X4 .. TX_64X16).
constant char  kShift1 = -4;  // identical for every TxSize

// TxType -> 1-D types (DCT=0, ADST=1, FLIPADST=2, IDTX=3).
constant uchar kVtx[16] = {0, 1, 0, 1, 2, 0, 2, 1, 2, 3, 0, 3, 1, 3, 2, 3};
constant uchar kHtx[16] = {0, 0, 1, 1, 0, 2, 2, 2, 1, 3, 3, 0, 3, 1, 3, 2};

// TxfmType enum (SVT-AV1): DCT4..DCT64 = 0..4, ADST4..ADST32 = 5..8, IDENTITY4..64 = 9..13.
constant uchar kTxfmTypeLs[5][4] = {
    {0, 5, 5, 9}, {1, 6, 6, 10}, {2, 7, 7, 11}, {3, 8, 8, 12}, {4, 255, 255, 13}};
constant uchar kStageNum[14] = {4, 6, 8, 10, 12, 7, 8, 10, 12, 1, 1, 1, 1, 1};

// Per-TxSize specialization: the host builds one pipeline per TxSize with function constant 0 set,
// so w/h/shift are compile-time constants, loops fully unroll and temp arrays stay in registers.
// Without the constant the kernel stays generic (reads p.tx_size).
constant uint kFcTxSize [[function_constant(0)]];
constant bool kHasFcTx = is_function_constant_defined(kFcTxSize);

static inline uint tx_w(uint t) {
    return t == 0 ? 4 : t == 1 ? 8 : t == 2 ? 16 : t == 3 ? 32 : t == 4 ? 64 : t == 5 ? 4 : t == 6 ? 8 :
           t == 7 ? 8 : t == 8 ? 16 : t == 9 ? 16 : t == 10 ? 32 : t == 11 ? 32 : t == 12 ? 64 : t == 13 ? 4 :
           t == 14 ? 16 : t == 15 ? 8 : t == 16 ? 32 : t == 17 ? 16 : 64;
}
static inline uint tx_h(uint t) {
    return t == 0 ? 4 : t == 1 ? 8 : t == 2 ? 16 : t == 3 ? 32 : t == 4 ? 64 : t == 5 ? 8 : t == 6 ? 4 :
           t == 7 ? 16 : t == 8 ? 8 : t == 9 ? 32 : t == 10 ? 16 : t == 11 ? 64 : t == 12 ? 32 : t == 13 ? 16 :
           t == 14 ? 4 : t == 15 ? 32 : t == 16 ? 8 : t == 17 ? 64 : 16;
}
static inline int tx_shift0(uint t) {
    return t == 0 || t == 5 || t == 6 ? 0 : (t == 2 || t == 3 || t == 4 || t >= 15) ? -2 : -1;
}

static inline uint log2_idx(uint n) { return n == 4 ? 0 : n == 8 ? 1 : n == 16 ? 2 : n == 32 ? 3 : 4; }

static inline void run_1d(uint type, thread const int32_t* in, thread int32_t* out,
                          thread const int8_t* sr) {
    switch (type) {
    case 0: mav1_idct4_new(in, out, MAV1_INV_COS_BIT, sr); break;
    case 1: mav1_idct8_new(in, out, MAV1_INV_COS_BIT, sr); break;
    case 2: mav1_idct16_new(in, out, MAV1_INV_COS_BIT, sr); break;
    case 3: mav1_idct32_new(in, out, MAV1_INV_COS_BIT, sr); break;
    case 4: mav1_idct64_new(in, out, MAV1_INV_COS_BIT, sr); break;
    case 5: mav1_iadst4_new(in, out, MAV1_INV_COS_BIT, sr); break;
    case 6: mav1_iadst8_new(in, out, MAV1_INV_COS_BIT, sr); break;
    case 7: mav1_iadst16_new(in, out, MAV1_INV_COS_BIT, sr); break;
    case 8: mav1_iadst32_new(in, out, MAV1_INV_COS_BIT, sr); break;
    case 9: mav1_iidentity4_c(in, out, MAV1_INV_COS_BIT, sr); break;
    case 10: mav1_iidentity8_c(in, out, MAV1_INV_COS_BIT, sr); break;
    case 11: mav1_iidentity16_c(in, out, MAV1_INV_COS_BIT, sr); break;
    case 12: mav1_iidentity32_c(in, out, MAV1_INV_COS_BIT, sr); break;
    default: mav1_iidentity64_c(in, out, MAV1_INV_COS_BIT, sr); break;
    }
}

template <typename Pixel>
static inline void inv_txfm_add_impl(device const int32_t* coeffs,
                                     device const InvTxfmBlock* blocks,
                                     device const Pixel* pred,
                                     device Pixel* dst,
                                     constant InvTxfmParams& p,
                                     threadgroup int32_t* tg_buf,
                                     uint tid, uint tg_id) {
    const uint tx  = kHasFcTx ? kFcTxSize : p.tx_size;
    const uint w   = tx_w(tx);
    const uint h   = tx_h(tx);
    const uint T   = p.threads_per_block;
    const uint lb  = tid / T;             // local block within threadgroup
    const uint ln  = tid - lb * T;        // lane within block
    const uint bi  = tg_id * p.blocks_per_tg + lb;
    const bool live = (lb < p.blocks_per_tg) && (bi < p.num_blocks);

    // Row stride padded to w + 1: the row pass writes buf[r * ws + c] with one thread per row, so an
    // unpadded stride that is a multiple of 32 would put every thread in the same memory bank.
    const uint ws = w + 1;
    threadgroup int32_t* buf = tg_buf + lb * (ws * h);

    InvTxfmBlock blk = {0, 0, 0, 0};
    if (live) {
        blk = blocks[bi];
    }
    const uint vtx = kVtx[blk.tx_type & 15];
    const uint htx = kHtx[blk.tx_type & 15];
    const uint row_type = kTxfmTypeLs[log2_idx(w)][htx];
    const uint col_type = kTxfmTypeLs[log2_idx(h)][vtx];
    const bool lr_flip = htx == 2;
    const bool ud_flip = vtx == 2;
    const int  bd = (int)p.bd;
    const int8_t opt_row = bd == 8 ? 16 : (bd == 10 ? 18 : 20);
    const int8_t opt_col = bd == 8 ? 16 : (bd == 10 ? 16 : 18);

    int8_t sr_row[12];
    int8_t sr_col[12];
    for (uint i = 0; i < 12; ++i) {
        sr_row[i] = (live && row_type != 255 && i < kStageNum[row_type]) ? opt_row : 0;
        sr_col[i] = (live && col_type != 255 && i < kStageNum[col_type]) ? opt_col : 0;
    }

    int32_t temp_in[64];
    int32_t temp_out[64];

    const uint in_w = min(w, 32u);
    const uint in_h = min(h, 32u);

    // ---- Stage coefficients into threadgroup memory with coalesced loads ----
    // Lanes of a block read consecutive int32s (the block's coefficients are contiguous), instead of
    // each row-thread striding through device memory. 64-point sizes zero-fill the upper half.
    if (live) {
        device const int32_t* in = coeffs + blk.coeff_offset;
        const uint n_in = in_w * in_h;
        for (uint i = ln; i < n_in; i += T) {
            const uint r = i / in_w, c = i - r * in_w;
            buf[r * ws + c] = in[i];
        }
        if (in_w < w || in_h < h) {
            for (uint i = ln; i < w * h; i += T) {
                const uint r = i / w, c = i - r * w;
                if (r >= in_h || c >= in_w) buf[r * ws + c] = 0;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Row transforms (each thread owns whole rows, so in-place update is race-free) ----
    if (live) {
        const bool rect1 = (w == 2 * h) || (h == 2 * w);
        const int  s0 = tx_shift0(tx);
        for (uint r = ln; r < h; r += T) {
            for (uint c = 0; c < w; ++c) {
                int32_t v = buf[r * ws + c];
                if (rect1) {
                    // Raw coefficients are not yet clamped: keep this pre-scale in 64-bit.
                    v = (int32_t)(((int64_t)v * MAV1_NEW_INV_SQRT2 + ((int64_t)1 << (new_sqrt2_bits - 1))) >>
                                  new_sqrt2_bits);
                }
                temp_in[c] = clamp_value(v, (int8_t)(bd + 8));
            }
            run_1d(row_type, temp_in, temp_out, sr_row);
            for (uint c = 0; c < w; ++c) {
                int32_t v = temp_out[c];
                if (s0 < 0) {
                    v = round_shift(v, -s0);
                } else if (s0 > 0) {
                    v = v * (1 << s0);
                }
                buf[r * ws + c] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Column transforms + reconstruction ----
    if (live) {
        const int32_t int_max = (1 << (7 + bd)) - 1 + (914 << (bd - 7));
        const int32_t int_min = -int_max - 1;
        const int32_t pix_max = (1 << bd) - 1;
        device const Pixel* pr = pred + blk.y * p.pred_stride + blk.x;
        device Pixel*       ds = dst + blk.y * p.dst_stride + blk.x;
        const int8_t col_clamp = (int8_t)max(bd + 6, 16);
        for (uint c = ln; c < w; c += T) {
            const uint sc = lr_flip ? (w - 1 - c) : c;
            for (uint r = 0; r < h; ++r) {
                temp_in[r] = clamp_value(buf[r * ws + sc], col_clamp);
            }
            run_1d(col_type, temp_in, temp_out, sr_col);
            for (uint r = 0; r < h; ++r) {
                int32_t v = round_shift(temp_out[ud_flip ? (h - 1 - r) : r], -kShift1);
                v = clamp(v, int_min, int_max);
                const int32_t o = clamp((int32_t)pr[r * p.pred_stride + c] + v, 0, pix_max);
                ds[r * p.dst_stride + c] = (Pixel)o;
            }
        }
    }
}

kernel void av1_inv_txfm_add_u8(device const int32_t*      coeffs [[buffer(0)]],
                                device const InvTxfmBlock* blocks [[buffer(1)]],
                                device const uchar*        pred   [[buffer(2)]],
                                device uchar*              dst    [[buffer(3)]],
                                constant InvTxfmParams&    p      [[buffer(4)]],
                                threadgroup int32_t*       tg_buf [[threadgroup(0)]],
                                uint tid   [[thread_index_in_threadgroup]],
                                uint tg_id [[threadgroup_position_in_grid]]) {
    inv_txfm_add_impl<uchar>(coeffs, blocks, pred, dst, p, tg_buf, tid, tg_id);
}

kernel void av1_inv_txfm_add_u16(device const int32_t*      coeffs [[buffer(0)]],
                                 device const InvTxfmBlock* blocks [[buffer(1)]],
                                 device const ushort*       pred   [[buffer(2)]],
                                 device ushort*             dst    [[buffer(3)]],
                                 constant InvTxfmParams&    p      [[buffer(4)]],
                                 threadgroup int32_t*       tg_buf [[threadgroup(0)]],
                                 uint tid   [[thread_index_in_threadgroup]],
                                 uint tg_id [[threadgroup_position_in_grid]]) {
    inv_txfm_add_impl<ushort>(coeffs, blocks, pred, dst, p, tg_buf, tid, tg_id);
}
