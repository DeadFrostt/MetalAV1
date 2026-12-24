#pragma once
// C ABI to upstream SVT-AV1 reconstruction primitives (test/bench reference only).
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { MAV1_REF_IMPL_C = 0, MAV1_REF_IMPL_SIMD = 1 };

// Initialise SVT-AV1's RTCD table (NEON/DotProd/I8MM; idempotent). The C impl never uses RTCD.
void mav1_ref_setup_rtcd(int use_simd);
int  mav1_ref_tx_max_eob(int tx_size);

// 8-bit: dst = clip(pred + inv_txfm(coeff)). impl: MAV1_REF_IMPL_C (normative per-size C) or
// MAV1_REF_IMPL_SIMD (dav1d NEON inverse transform shipped in SVT-AV1 on aarch64).
void mav1_ref_inv_txfm_add_u8(const int32_t* coeff, const uint8_t* pred, int pred_stride, uint8_t* dst,
                              int dst_stride, int tx_size, int tx_type, int impl);

// High bit depth (bd = 10/12): MAV1_REF_IMPL_C = normative per-size C, MAV1_REF_IMPL_SIMD = SVT NEON.
void mav1_ref_inv_txfm_add_u16(const int32_t* coeff, const uint16_t* pred, int pred_stride, uint16_t* dst,
                               int dst_stride, int tx_size, int tx_type, int bd, int impl);

// Intra prediction into dst (uint8_t* if bd == 8, else uint16_t*; stride in samples).
// above points at above[0] and above[-1] must be valid (top-left). mode = AV1 PredictionMode
// (DC/V/H/SMOOTH/SMOOTH_V/SMOOTH_H/PAETH); have_left/have_above select the DC variant.
// impl: MAV1_REF_IMPL_C (per-size C) or MAV1_REF_IMPL_SIMD (SVT dispatch tables, NEON).
int mav1_ref_intra_pred(int mode, int have_left, int have_above, int tx_size, const uint16_t* above,
                        const uint16_t* left, void* dst, int dst_stride, int bd, int impl);

// Directional intra (zones 1/2/3; 90/180 -> V/H). above/left point at index 0 and must be valid
// on [-16, 272). impl: C (per-zone *_c) or SIMD (SVT RTCD NEON).
int mav1_ref_intra_dr(int tx_size, int angle, int upsample_above, int upsample_left, const uint16_t* above,
                      const uint16_t* left, void* dst, int dst_stride, int bd, int impl);

// In-place edge prep in upstream order (corner, filter above/left, upsample above/left).
void mav1_ref_intra_edge_prep(uint16_t* above, uint16_t* left, int corner, int ab_le, int strength_above,
                              int strength_left, int n_filt_above, int n_filt_left, int n_up_above, int n_up_left,
                              int bd, int impl);

// Coded size of a transform block (64-point sizes are coded as 32). Returns 0 for an invalid tx_size.
int mav1_ref_txb_size(int tx_size, int* width, int* height);

// RDOQ context kernel: TX_CLASS_2D coefficient contexts of the first rows rows of a block whose
// levels (width x height, row-major, no padding) are levels_wxh. Runs SVT's C kernel into out_c and
// the NEON kernel MetalAV1 adds (svt_av1_get_nz_map_contexts_2d_rows_neon) into out_simd, both at
// least 32x32 bytes and 32-byte aligned. Returns the number of differing entries among the first
// rows * width, or -1 for invalid arguments.
int mav1_ref_nz_ctx_2d_rows(const uint8_t* levels_wxh, int tx_size, int rows, int8_t* out_c, int8_t* out_simd);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
extern "C" {
#endif
/* ---- Arm DotProd / NEON kernel comparisons (neon audit) ---- */
int mav1_ref_sad_dotprod(const uint8_t* src, int src_stride, const uint8_t* ref, int ref_stride, int width,
                         int height, uint32_t* out_c, uint32_t* out_dotprod);
int mav1_ref_sadx4d_dotprod(const uint8_t* src, int src_stride, const uint8_t* const refs[4], int ref_stride,
                            int width, int height, uint32_t out_c[4], uint32_t out_dotprod[4]);
int mav1_ref_compute_stats_dotprod(int wiener_win, const uint8_t* dgd, const uint8_t* src, int h_start, int h_end,
                                   int v_start, int v_end, int dgd_stride, int src_stride, int64_t* M_c,
                                   int64_t* H_c, int64_t* M_dp, int64_t* H_dp);
int mav1_ref_compute_mean_dotprod(uint8_t* block, int stride, int width, int height, uint64_t out[2]);
int mav1_ref_initbuf_dotprod(uint32_t count128, uint32_t count32, uint32_t value);
int mav1_ref_mem_compare(int size, int value, int mode);
int mav1_ref_nxm_sad_dotprod(const uint8_t* src, int src_stride, const uint8_t* ref, int ref_stride, int width,
                             int height, uint32_t* out_c, uint32_t* out_dotprod);
#ifdef __cplusplus
}
#endif
