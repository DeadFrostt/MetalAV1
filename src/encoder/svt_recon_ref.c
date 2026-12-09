/*
 * MetalAV1 test/bench shim exposing upstream SVT-AV1 reconstruction primitives
 * (C reference and the NEON kernels the shipping encoder uses, which for 8-bit are
 * dav1d's own inverse transforms) behind a plain C ABI. Compiled against SVT-AV1's
 * internal headers so struct/enum layouts always match the linked library.
 */
#include <stdint.h>
#include <string.h>

#include "definitions.h"
#include "inv_transforms.h"
#include "common_dsp_rtcd.h"
#include "aom_dsp_rtcd.h"
#include "common_utils.h"

#include "metalav1/svt_recon_ref.h"

static int g_rtcd_ready = 0;

void mav1_ref_setup_rtcd(int use_simd) {
    // On Apple Silicon SVT-AV1 is built with CONFIG_ARM_NEON_IS_GUARANTEED, so its RTCD table has
    // no C fallback: it can only be populated with the full NEON/DotProd/I8MM set. The pure-C
    // reference below therefore bypasses RTCD and calls the per-size normative C functions.
    (void)use_simd;
    if (!g_rtcd_ready) {
        svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags_to_use());
        g_rtcd_ready = 1;
    }
}

int mav1_ref_tx_max_eob(int tx_size) { return av1_get_max_eob((TxSize)tx_size); }

// Pure normative C (no RTCD): dst16 = clip(pred16 + inv_txfm(coeff)).
static void inv_txfm_add_c16(const int32_t* in, uint16_t* r, int rs, uint16_t* w, int ws, TxSize tx, TxType t,
                             int bd) {
    const int32_t eob = av1_get_max_eob(tx);
    switch (tx) {
    case TX_4X4: svt_av1_inv_txfm2d_add_4x4_c(in, r, rs, w, ws, t, bd); break;
    case TX_8X8: svt_av1_inv_txfm2d_add_8x8_c(in, r, rs, w, ws, t, bd); break;
    case TX_16X16: svt_av1_inv_txfm2d_add_16x16_c(in, r, rs, w, ws, t, bd); break;
    case TX_32X32: svt_av1_inv_txfm2d_add_32x32_c(in, r, rs, w, ws, t, bd); break;
    case TX_64X64: svt_av1_inv_txfm2d_add_64x64_c(in, r, rs, w, ws, t, bd); break;
    case TX_4X8: svt_av1_inv_txfm2d_add_4x8_c(in, r, rs, w, ws, t, tx, bd); break;
    case TX_8X4: svt_av1_inv_txfm2d_add_8x4_c(in, r, rs, w, ws, t, tx, bd); break;
    case TX_4X16: svt_av1_inv_txfm2d_add_4x16_c(in, r, rs, w, ws, t, tx, bd); break;
    case TX_16X4: svt_av1_inv_txfm2d_add_16x4_c(in, r, rs, w, ws, t, tx, bd); break;
    case TX_8X16: svt_av1_inv_txfm2d_add_8x16_c(in, r, rs, w, ws, t, tx, eob, bd); break;
    case TX_16X8: svt_av1_inv_txfm2d_add_16x8_c(in, r, rs, w, ws, t, tx, eob, bd); break;
    case TX_16X32: svt_av1_inv_txfm2d_add_16x32_c(in, r, rs, w, ws, t, tx, eob, bd); break;
    case TX_32X16: svt_av1_inv_txfm2d_add_32x16_c(in, r, rs, w, ws, t, tx, eob, bd); break;
    case TX_8X32: svt_av1_inv_txfm2d_add_8x32_c(in, r, rs, w, ws, t, tx, eob, bd); break;
    case TX_32X8: svt_av1_inv_txfm2d_add_32x8_c(in, r, rs, w, ws, t, tx, eob, bd); break;
    case TX_32X64: svt_av1_inv_txfm2d_add_32x64_c(in, r, rs, w, ws, t, tx, eob, bd); break;
    case TX_64X32: svt_av1_inv_txfm2d_add_64x32_c(in, r, rs, w, ws, t, tx, eob, bd); break;
    case TX_16X64: svt_av1_inv_txfm2d_add_16x64_c(in, r, rs, w, ws, t, tx, eob, bd); break;
    case TX_64X16: svt_av1_inv_txfm2d_add_64x16_c(in, r, rs, w, ws, t, tx, eob, bd); break;
    default: break;
    }
}

void mav1_ref_inv_txfm_add_u8(const int32_t* coeff, const uint8_t* pred, int pred_stride, uint8_t* dst,
                              int dst_stride, int tx_size, int tx_type, int impl) {
    const int w = tx_size_wide[tx_size], h = tx_size_high[tx_size];
    mav1_ref_setup_rtcd(1); /* C 2D transforms may call RTCD helpers */
    if (impl == MAV1_REF_IMPL_C) {
        uint16_t tmp[64 * 64];
        for (int r = 0; r < h; ++r)
            for (int c = 0; c < w; ++c) tmp[r * 64 + c] = pred[r * pred_stride + c];
        inv_txfm_add_c16(coeff, tmp, 64, tmp, 64, (TxSize)tx_size, (TxType)tx_type, 8);
        for (int r = 0; r < h; ++r)
            for (int c = 0; c < w; ++c) dst[r * dst_stride + c] = (uint8_t)tmp[r * 64 + c];
        return;
    }
    mav1_ref_setup_rtcd(1);
    TxfmParam p;
    memset(&p, 0, sizeof(p));
    p.tx_type  = (TxType)tx_type;
    p.tx_size  = (TxSize)tx_size;
    p.lossless = 0;
    p.bd       = 8;
    p.is_hbd   = 1;
    p.eob      = av1_get_max_eob((TxSize)tx_size);
    // The 8-bit path SVT-AV1 ships on aarch64: dav1d's NEON inverse transform.
    svt_dav1d_inv_txfm_add_neon(coeff, (uint8_t*)pred, pred_stride, dst, dst_stride, &p);
}

void mav1_ref_inv_txfm_add_u16(const int32_t* coeff, const uint16_t* pred, int pred_stride, uint16_t* dst,
                               int dst_stride, int tx_size, int tx_type, int bd, int impl) {
    mav1_ref_setup_rtcd(1);
    if (impl == MAV1_REF_IMPL_C) {
        const int w = tx_size_wide[tx_size], h = tx_size_high[tx_size];
        for (int r = 0; r < h; ++r) memcpy(dst + r * dst_stride, pred + r * pred_stride, (size_t)w * 2);
        inv_txfm_add_c16(coeff, dst, dst_stride, dst, dst_stride, (TxSize)tx_size, (TxType)tx_type, bd);
        return;
    }
    mav1_ref_setup_rtcd(1);
    // Highbd path through SVT's RTCD table (NEON kernels the encoder uses for 10-bit).
    svt_aom_inv_transform_recon((int32_t*)coeff, CONVERT_TO_BYTEPTR(pred), (uint32_t)pred_stride,
                                CONVERT_TO_BYTEPTR(dst), (uint32_t)dst_stride, (TxSize)tx_size, (uint32_t)bd,
                                (TxType)tx_type, PLANE_TYPE_Y, (uint32_t)av1_get_max_eob((TxSize)tx_size), 0);
}

/* ------------------------------------------------------------------------------------------
 * Intra prediction references.
 * C: per-size svt_aom_*_predictor_WxH_c functions (no RTCD).
 * SIMD: SVT-AV1's own dispatch tables (svt_aom_eb_pred / svt_aom_dc_pred, + _high), which hold
 *       the NEON predictors after RTCD + svt_aom_init_intra_predictors_internal().
 * ------------------------------------------------------------------------------------------ */
#include "intra_prediction.h"

void svt_aom_init_intra_predictors_internal(void);

#define MAV1_TX_ROW(pfx, type, sfx)                                                                         \
    {pfx##type##_predictor_4x4##sfx,   pfx##type##_predictor_8x8##sfx,   pfx##type##_predictor_16x16##sfx, \
     pfx##type##_predictor_32x32##sfx, pfx##type##_predictor_64x64##sfx, pfx##type##_predictor_4x8##sfx,   \
     pfx##type##_predictor_8x4##sfx,   pfx##type##_predictor_8x16##sfx,  pfx##type##_predictor_16x8##sfx,  \
     pfx##type##_predictor_16x32##sfx, pfx##type##_predictor_32x16##sfx, pfx##type##_predictor_32x64##sfx, \
     pfx##type##_predictor_64x32##sfx, pfx##type##_predictor_4x16##sfx,  pfx##type##_predictor_16x4##sfx,  \
     pfx##type##_predictor_8x32##sfx,  pfx##type##_predictor_32x8##sfx,  pfx##type##_predictor_16x64##sfx, \
     pfx##type##_predictor_64x16##sfx}

/* Index: 0 dc_128, 1 dc_top, 2 dc_left, 3 dc, 4 v, 5 h, 6 smooth, 7 smooth_v, 8 smooth_h, 9 paeth */
static const IntraPredFn kIntraC[10][TX_SIZES_ALL] = {
    MAV1_TX_ROW(svt_aom_, dc_128, _c), MAV1_TX_ROW(svt_aom_, dc_top, _c), MAV1_TX_ROW(svt_aom_, dc_left, _c),
    MAV1_TX_ROW(svt_aom_, dc, _c),     MAV1_TX_ROW(svt_aom_, v, _c),      MAV1_TX_ROW(svt_aom_, h, _c),
    MAV1_TX_ROW(svt_aom_, smooth, _c), MAV1_TX_ROW(svt_aom_, smooth_v, _c), MAV1_TX_ROW(svt_aom_, smooth_h, _c),
    MAV1_TX_ROW(svt_aom_, paeth, _c)};
static const IntraHighPredFn kIntraHighC[10][TX_SIZES_ALL] = {
    MAV1_TX_ROW(svt_aom_highbd_, dc_128, _c),   MAV1_TX_ROW(svt_aom_highbd_, dc_top, _c),
    MAV1_TX_ROW(svt_aom_highbd_, dc_left, _c),  MAV1_TX_ROW(svt_aom_highbd_, dc, _c),
    MAV1_TX_ROW(svt_aom_highbd_, v, _c),        MAV1_TX_ROW(svt_aom_highbd_, h, _c),
    MAV1_TX_ROW(svt_aom_highbd_, smooth, _c),   MAV1_TX_ROW(svt_aom_highbd_, smooth_v, _c),
    MAV1_TX_ROW(svt_aom_highbd_, smooth_h, _c), MAV1_TX_ROW(svt_aom_highbd_, paeth, _c)};

static int intra_index(int mode, int have_left, int have_above) {
    switch (mode) {
    case DC_PRED: return (have_left ? 2 : 0) + (have_above ? 1 : 0);
    case V_PRED: return 4;
    case H_PRED: return 5;
    case SMOOTH_PRED: return 6;
    case SMOOTH_V_PRED: return 7;
    case SMOOTH_H_PRED: return 8;
    case PAETH_PRED: return 9;
    default: return -1;
    }
}

static int g_intra_ready = 0;

int mav1_ref_intra_pred(int mode, int have_left, int have_above, int tx_size, const uint16_t* above,
                        const uint16_t* left, void* dst, int dst_stride, int bd, int impl) {
    const int idx = intra_index(mode, have_left, have_above);
    if (idx < 0) return -1;
    mav1_ref_setup_rtcd(1); /* C predictors use RTCD helpers (svt_memcpy / svt_aom_memset16) */
    const int w = tx_size_wide[tx_size], h = tx_size_high[tx_size];
    if (bd == 8) {
        uint8_t a8[1 + 64], l8[64];
        for (int i = -1; i < w; ++i) a8[1 + i] = (uint8_t)above[i];
        for (int i = 0; i < h; ++i) l8[i] = (uint8_t)left[i];
        IntraPredFn fn;
        if (impl == MAV1_REF_IMPL_C) {
            fn = kIntraC[idx][tx_size];
        } else {
            mav1_ref_setup_rtcd(1);
            if (!g_intra_ready) { svt_aom_init_intra_predictors_internal(); g_intra_ready = 1; }
            fn = mode == DC_PRED ? svt_aom_dc_pred[have_left][have_above][tx_size] : svt_aom_eb_pred[mode][tx_size];
        }
        fn((uint8_t*)dst, dst_stride, a8 + 1, l8);
    } else {
        IntraHighPredFn fn;
        if (impl == MAV1_REF_IMPL_C) {
            fn = kIntraHighC[idx][tx_size];
        } else {
            mav1_ref_setup_rtcd(1);
            if (!g_intra_ready) { svt_aom_init_intra_predictors_internal(); g_intra_ready = 1; }
            fn = mode == DC_PRED ? svt_aom_dc_pred_high[have_left][have_above][tx_size]
                                 : svt_aom_pred_high[mode][tx_size];
        }
        fn((uint16_t*)dst, dst_stride, above, left, bd);
    }
    return 0;
}

/* ---------------- Directional intra + edge preparation references ---------------- */
static int dr_dx(int angle) {
    static const uint16_t d[90] = {0,   0, 0, 1023, 0, 0, 547, 0, 0, 372, 0, 0, 0, 0, 273, 0, 0, 215,
                                   0,   0, 178, 0, 0, 151, 0, 0, 132, 0, 0, 116, 0, 0, 102, 0, 0, 0,
                                   90,  0, 0, 80, 0, 0, 71, 0, 0, 64, 0, 0, 57, 0, 0, 51, 0, 0,
                                   45,  0, 0, 0, 40, 0, 0, 35, 0, 0, 31, 0, 0, 27, 0, 0, 23, 0,
                                   0,   19, 0, 0, 15, 0, 0, 0, 0, 11, 0, 0, 7, 0, 0, 3, 0, 0};
    if (angle > 0 && angle < 90) return d[angle];
    if (angle > 90 && angle < 180) return d[180 - angle];
    return 1;
}
static int dr_dy(int angle) {
    static const uint16_t d[90] = {0,   0, 0, 1023, 0, 0, 547, 0, 0, 372, 0, 0, 0, 0, 273, 0, 0, 215,
                                   0,   0, 178, 0, 0, 151, 0, 0, 132, 0, 0, 116, 0, 0, 102, 0, 0, 0,
                                   90,  0, 0, 80, 0, 0, 71, 0, 0, 64, 0, 0, 57, 0, 0, 51, 0, 0,
                                   45,  0, 0, 0, 40, 0, 0, 35, 0, 0, 31, 0, 0, 27, 0, 0, 23, 0,
                                   0,   19, 0, 0, 15, 0, 0, 0, 0, 11, 0, 0, 7, 0, 0, 3, 0, 0};
    if (angle > 90 && angle < 180) return d[angle - 90];
    if (angle > 180 && angle < 270) return d[270 - angle];
    return 1;
}

int mav1_ref_intra_dr(int tx_size, int angle, int upsample_above, int upsample_left, const uint16_t* above,
                      const uint16_t* left, void* dst, int dst_stride, int bd, int impl) {
    const int w = tx_size_wide[tx_size], h = tx_size_high[tx_size];
    const int dx = dr_dx(angle), dy = dr_dy(angle);
    mav1_ref_setup_rtcd(1); /* C refs also call RTCD helpers (e.g. svt_memcpy) */
    if (angle == 90 || angle == 180) {
        return mav1_ref_intra_pred(angle == 90 ? V_PRED : H_PRED, 0, 0, tx_size, above, left, dst, dst_stride, bd,
                                   impl);
    }
    if (bd == 8) {
        uint8_t a8[288], l8[288];
        for (int i = 0; i < 288; ++i) {
            a8[i] = (uint8_t)above[i - 16];
            l8[i] = (uint8_t)left[i - 16];
        }
        const uint8_t* a = a8 + 16;
        const uint8_t* l = l8 + 16;
        uint8_t*       d = (uint8_t*)dst;
        if (angle < 90)
            (impl ? svt_av1_dr_prediction_z1 : svt_av1_dr_prediction_z1_c)(d, dst_stride, w, h, a, l, upsample_above,
                                                                          dx, dy);
        else if (angle < 180)
            (impl ? svt_av1_dr_prediction_z2 : svt_av1_dr_prediction_z2_c)(d, dst_stride, w, h, a, l, upsample_above,
                                                                          upsample_left, dx, dy);
        else
            (impl ? svt_av1_dr_prediction_z3 : svt_av1_dr_prediction_z3_c)(d, dst_stride, w, h, a, l, upsample_left,
                                                                          dx, dy);
    } else {
        uint16_t* d = (uint16_t*)dst;
        if (angle < 90)
            (impl ? svt_av1_highbd_dr_prediction_z1 : svt_av1_highbd_dr_prediction_z1_c)(
                d, dst_stride, w, h, above, left, upsample_above, dx, dy, bd);
        else if (angle < 180)
            (impl ? svt_av1_highbd_dr_prediction_z2 : svt_av1_highbd_dr_prediction_z2_c)(
                d, dst_stride, w, h, above, left, upsample_above, upsample_left, dx, dy, bd);
        else
            (impl ? svt_av1_highbd_dr_prediction_z3 : svt_av1_highbd_dr_prediction_z3_c)(
                d, dst_stride, w, h, above, left, upsample_left, dx, dy, bd);
    }
    return 0;
}

void mav1_ref_intra_edge_prep(uint16_t* above, uint16_t* left, int corner, int ab_le, int strength_above,
                              int strength_left, int n_filt_above, int n_filt_left, int n_up_above, int n_up_left,
                              int bd, int impl) {
    mav1_ref_setup_rtcd(1); /* C refs also call RTCD helpers (e.g. svt_memcpy) */
    if (bd == 8) {
        uint8_t a8[288], l8[288];
        for (int i = 0; i < 288; ++i) {
            a8[i] = (uint8_t)above[i - 16];
            l8[i] = (uint8_t)left[i - 16];
        }
        uint8_t* a = a8 + 16;
        uint8_t* l = l8 + 16;
        if (corner) filter_intra_edge_corner(a, l);
        if (n_filt_above) (impl ? svt_av1_filter_intra_edge : svt_av1_filter_intra_edge_c)(a - ab_le, n_filt_above, strength_above);
        if (n_filt_left) (impl ? svt_av1_filter_intra_edge : svt_av1_filter_intra_edge_c)(l - ab_le, n_filt_left, strength_left);
        if (n_up_above) (impl ? svt_av1_upsample_intra_edge : svt_av1_upsample_intra_edge_c)(a, n_up_above);
        if (n_up_left) (impl ? svt_av1_upsample_intra_edge : svt_av1_upsample_intra_edge_c)(l, n_up_left);
        for (int i = 0; i < 288; ++i) {
            above[i - 16] = a8[i];
            left[i - 16]  = l8[i];
        }
    } else {
        if (corner) filter_intra_edge_corner_high(above, left);
        if (n_filt_above)
            (impl ? svt_av1_filter_intra_edge_high : svt_av1_filter_intra_edge_high_c)(above - ab_le, n_filt_above,
                                                                                     strength_above);
        if (n_filt_left)
            (impl ? svt_av1_filter_intra_edge_high : svt_av1_filter_intra_edge_high_c)(left - ab_le, n_filt_left,
                                                                                     strength_left);
        /* No SIMD highbd upsample is registered in SVT-AV1 RTCD: C for both impls. */
        if (n_up_above) svt_av1_upsample_intra_edge_high_c(above, n_up_above, bd);
        if (n_up_left) svt_av1_upsample_intra_edge_high_c(left, n_up_left, bd);
    }
}

/* ---- RDOQ context kernel (TX_CLASS_2D contexts of the first rows of a transform block) ---- */

/* Declared in aom_dsp_rtcd.h under METALAV1_ENABLE, which is only defined inside the SVT-AV1 build. */
void svt_av1_get_nz_map_contexts_2d_rows_neon(const uint8_t* const levels, const TxSize tx_size, const int32_t rows,
                                              int8_t* const coeff_contexts);

int mav1_ref_txb_size(int tx_size, int* width, int* height) {
    if (tx_size < 0 || tx_size >= TX_SIZES_ALL) {
        return 0;
    }
    *width  = get_txb_wide((TxSize)tx_size);
    *height = get_txb_high((TxSize)tx_size);
    return 1;
}

int mav1_ref_nz_ctx_2d_rows(const uint8_t* levels_wxh, int tx_size, int rows, int8_t* out_c, int8_t* out_simd) {
    /* levels_buf as svt_av1_txb_init_levels() leaves it: width x height levels, TX_PAD_HOR zero columns to
       the right of every row and zero rows below. */
    DECLARE_ALIGNED(32, uint8_t, levels_buf[TX_PAD_2D]);
    int width, height;
    if (!mav1_ref_txb_size(tx_size, &width, &height) || rows < 1 || rows > height) {
        return -1;
    }
    memset(levels_buf, 0, sizeof(levels_buf));
    uint8_t* const levels = set_levels(levels_buf, width, height);
    for (int r = 0; r < height; ++r) {
        memcpy(levels + r * (width + TX_PAD_HOR), levels_wxh + r * width, (size_t)width);
    }
    svt_av1_get_nz_map_contexts_2d_rows_c(levels, (TxSize)tx_size, rows, out_c);
    svt_av1_get_nz_map_contexts_2d_rows_neon(levels, (TxSize)tx_size, rows, out_simd);
    int diff = 0;
    for (int i = 0; i < rows * width; ++i) {
        diff += out_c[i] != out_simd[i];
    }
    return diff;
}
