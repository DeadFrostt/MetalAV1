#ifndef METALAV1_SVT_CAPTURE_H
#define METALAV1_SVT_CAPTURE_H

// Verification-only capture of real SVT-AV1 normative operations (8-bit), used to replay them on
// the Metal kernels and require bit-exact equality (tools/replay_capture.cpp). Active only when
// METALAV1_CAPTURE_DIR is set; otherwise every call is a cheap no-op. Never used in production.

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define METALAV1_CAP_EDGE_LEN 160  // samples [-16, 144) of SVT's above_row / left_col

// One intra prediction exactly as computed by SVT's build_intra_predictors().
typedef struct MetalAv1IntraCapture {
    uint32_t magic;           // 'INTR'
    uint8_t  tx_size;         // AV1 TxSize
    uint8_t  mode;            // PredictionMode (DC..PAETH)
    uint16_t p_angle;         // directional angle (0 for non-directional)
    uint8_t  dc_have_left;    // DC variant selectors (n_left_px > 0, n_top_px > 0)
    uint8_t  dc_have_above;
    uint8_t  upsample_above;  // directional only
    uint8_t  upsample_left;
    // Edge-prep ops actually executed (IntraEdgeOpsDesc semantics)
    uint8_t  corner;
    uint8_t  ab_le;
    uint8_t  strength_above;
    uint8_t  strength_left;
    uint16_t n_filt_above;
    uint16_t n_filt_left;
    uint16_t n_up_above;
    uint16_t n_up_left;
    uint8_t  raw_above[METALAV1_CAP_EDGE_LEN];  // before filtering/upsampling
    uint8_t  raw_left[METALAV1_CAP_EDGE_LEN];
    uint8_t  pred[64 * 64];                    // SVT output, row-major w x h
} MetalAv1IntraCapture;

// One inverse transform + reconstruction exactly as computed by SVT (8-bit recon path).
typedef struct MetalAv1ReconCapture {
    uint32_t magic;    // 'RECN'
    uint8_t  tx_size;
    uint8_t  tx_type;
    uint16_t eob;
    int32_t  coeff[32 * 32];  // min(w,32) x min(h,32) dequantized coefficients
    uint8_t  pred[64 * 64];   // prediction input, row-major w x h
    uint8_t  recon[64 * 64];  // SVT output
} MetalAv1ReconCapture;

int  metalav1_capture_enabled(void);
void metalav1_capture_intra(const MetalAv1IntraCapture* rec);
void metalav1_capture_recon(const MetalAv1ReconCapture* rec);

#ifdef __cplusplus
}
#endif

#endif  // METALAV1_SVT_CAPTURE_H
