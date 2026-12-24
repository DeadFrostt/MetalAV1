/* av2_highbd_quantize_fp for Arm; same results as the Intel version. */
#include <arm_neon.h>
#include "definitions.h"
#include "aom_dsp_rtcd.h"

void av2_highbd_quantize_fp_neon(const tran_low_t* coeff, intptr_t n, const int32_t* zbin, const int32_t* round, const int32_t* quant,
                                 const int32_t* quant_shift, tran_low_t* qcoeff, tran_low_t* dqcoeff, const int32_t* dequant,
                                 uint16_t* eob_ptr, const int16_t* scan, const int16_t* iscan, int16_t log_scale,
                                 int use_tcq_deadzone_boost) {
    (void)zbin, (void)quant_shift, (void)scan;
    const int       dq_shift = log_scale + QUANT_TABLE_BITS;
    const int64x2_t q_shift  = vdupq_n_s64(-(16 - log_scale + QUANT_FP_BITS));
    const int32x4_t s_shift = vdupq_n_s32(1 + dq_shift), dq_shr = vdupq_n_s32(-dq_shift);
    const int32x4_t dq_round = vdupq_n_s32((1 << QUANT_TABLE_BITS) >> 1);
    int32x4_t       rnd = vdupq_n_s32(ROUND_POWER_OF_TWO(round[1], log_scale)), qnt = vdupq_n_s32(quant[1]), deq = vdupq_n_s32(dequant[1]);
    const int32x4_t rnd1 = rnd, qnt1 = qnt, deq1 = deq;
    rnd                   = vsetq_lane_s32(ROUND_POWER_OF_TWO(round[0], log_scale), rnd, 0);
    qnt                   = vsetq_lane_s32(quant[0], qnt, 0);
    deq                   = vsetq_lane_s32(dequant[0], deq, 0);
    int16x8_t eob         = vdupq_n_s16(0);
    for (intptr_t i = 0; i < n; i += 8) {
        int32x4_t nz[2];
        for (int k = 0; k < 2; k++) {
            const int32x4_t c = vld1q_s32(coeff + i + 4 * k), a = vabsq_s32(c), sign = vshrq_n_s32(c, 31);
            int32x4_t       q  = vaddq_s32(a, rnd);
            const int64x2_t lo = vshlq_s64(vmull_s32(vget_low_s32(q), vget_low_s32(qnt)), q_shift);
            const int64x2_t hi = vshlq_s64(vmull_high_s32(q, qnt), q_shift);
            q                  = vuzp1q_s32(vreinterpretq_s32_s64(lo), vreinterpretq_s32_s64(hi));
            const int32x4_t s  = vshlq_s32(a, s_shift);
            const uint32x4_t small = use_tcq_deadzone_boost == 1 ? vcgtq_s32(vmulq_n_s32(deq, 10), vmulq_n_s32(s, 9)) : vcgtq_s32(deq, s);
            q                  = vbicq_s32(q, vreinterpretq_s32_u32(small));
            int32x4_t dq       = vshlq_s32(vmlaq_s32(dq_round, q, deq), dq_shr);
            q                  = vsubq_s32(veorq_s32(q, sign), sign);
            dq                 = vsubq_s32(veorq_s32(dq, sign), sign);
            vst1q_s32(qcoeff + i + 4 * k, q);
            vst1q_s32(dqcoeff + i + 4 * k, dq);
            nz[k] = dq;
            rnd = rnd1, qnt = qnt1, deq = deq1;
        }
        const uint16x8_t used = vcombine_u16(vmovn_u32(vtstq_s32(nz[0], nz[0])), vmovn_u32(vtstq_s32(nz[1], nz[1])));
        const int16x8_t  pos  = vsubq_s16(vld1q_s16(iscan + i), vreinterpretq_s16_u16(used));
        eob                   = vmaxq_s16(eob, vandq_s16(pos, vreinterpretq_s16_u16(used)));
    }
    *eob_ptr = (uint16_t)vmaxvq_s16(eob);
}
