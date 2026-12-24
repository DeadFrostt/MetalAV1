#pragma once
/* Intel intrinsics on Arm through SIMDe. The shifts by "immediate" also accept variables, as gcc and clang allow on Intel. */
#include "simde/x86/avx2.h"
#include "simde/x86/fma.h"
#include "simde/x86/sse4.2.h"
#include <arm_neon.h>
#define SHF static inline __attribute__((always_inline))
#define SHIFT(NAME, T, SGN, BITS, N)                                                                                     \
    SHF simde__m128i sh_##NAME(simde__m128i a, int n) {                                                               \
        return simde__m128i_from_neon_##N(vshlq_##T(simde__m128i_to_neon_##N(a), vdupq_n_s##BITS(SGN n)));            \
    }                                                                                                                 \
    SHF simde__m256i sh256_##NAME(simde__m256i a, int n) {                                                            \
        return simde_mm256_set_m128i(sh_##NAME(simde_mm256_extracti128_si256(a, 1), n),                               \
                                     sh_##NAME(simde_mm256_castsi256_si128(a), n));                                   \
    }
SHIFT(slli_epi16, u16, +, 16, u16)
SHIFT(slli_epi32, u32, +, 32, u32)
SHIFT(slli_epi64, u64, +, 64, u64)
SHIFT(srli_epi16, u16, -, 16, u16)
SHIFT(srli_epi32, u32, -, 32, u32)
SHIFT(srli_epi64, u64, -, 64, u64)
SHIFT(srai_epi16, s16, -, 16, i16)
SHIFT(srai_epi32, s32, -, 32, i32)
#undef _mm_slli_epi16
#undef _mm_slli_epi32
#undef _mm_slli_epi64
#undef _mm_srli_epi16
#undef _mm_srli_epi32
#undef _mm_srli_epi64
#undef _mm_srai_epi16
#undef _mm_srai_epi32
#undef _mm256_slli_epi16
#undef _mm256_slli_epi32
#undef _mm256_slli_epi64
#undef _mm256_srli_epi16
#undef _mm256_srli_epi32
#undef _mm256_srli_epi64
#undef _mm256_srai_epi16
#undef _mm256_srai_epi32
#define _mm_slli_epi16 sh_slli_epi16
#define _mm_slli_epi32 sh_slli_epi32
#define _mm_slli_epi64 sh_slli_epi64
#define _mm_srli_epi16 sh_srli_epi16
#define _mm_srli_epi32 sh_srli_epi32
#define _mm_srli_epi64 sh_srli_epi64
#define _mm_srai_epi16 sh_srai_epi16
#define _mm_srai_epi32 sh_srai_epi32
#define _mm256_slli_epi16 sh256_slli_epi16
#define _mm256_slli_epi32 sh256_slli_epi32
#define _mm256_slli_epi64 sh256_slli_epi64
#define _mm256_srli_epi16 sh256_srli_epi16
#define _mm256_srli_epi32 sh256_srli_epi32
#define _mm256_srli_epi64 sh256_srli_epi64
#define _mm256_srai_epi16 sh256_srai_epi16
#define _mm256_srai_epi32 sh256_srai_epi32
#ifndef _mm256_zeroupper
#define _mm256_zeroupper() ((void)0)
#endif
