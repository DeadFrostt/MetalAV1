// Bit-exactness tests for the Metal AV1 reconstruction core (src/metal/av1_recon.metal).
//
// For every AV1 TxSize (19) x every TxType legal for that size x {8-bit, 10-bit}, the GPU
// result dst = clip(pred + inv_txfm(coeff)) must equal, sample for sample:
//   * SVT-AV1's normative C reference (svt_av1_inv_txfm_add_c / highbd C table), and
//   * the SIMD kernels SVT-AV1 actually ships on aarch64 (8-bit: dav1d's NEON inverse
//     transform; 10-bit: SVT NEON), i.e. what a conformant decoder computes.
// Coefficient regimes: realistic sparse/decaying, DC-only, all-zero, max-magnitude, and
// out-of-range "fuzz" values (C reference only: exercises the normative clamps).
// Also: odd strides, pixel extremes (0 / 255 / 1023), batch sizes 1 and large, in-place
// reconstruction, multi-size single-submission, and repeated-run determinism.
#include "metalav1/metal_backend.h"
#include "metalav1/svt_recon_ref.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace metalav1;

namespace {

int g_failures = 0;
int g_passed   = 0;

constexpr uint32_t kTypesAll[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
constexpr const char* kTxName[19] = {"4x4",   "8x8",   "16x16", "32x32", "64x64", "4x8",  "8x4",
                                     "8x16",  "16x8",  "16x32", "32x16", "32x64", "64x32", "4x16",
                                     "16x4",  "8x32",  "32x8",  "16x64", "64x16"};

// Legal TxTypes per size: union of the AV1 intra and inter transform sets (spec av1_get_ext_tx_set_type):
//   max dim 64 -> DCT_DCT only; 32 -> DCT_DCT, IDTX; 16 -> 9 DCT/ADST/FLIPADST combos + IDTX + V_DCT + H_DCT
//   (types 0..11); <= 8 -> all 16 (adds V/H_ADST, V/H_FLIPADST).
std::vector<uint32_t> legal_types(uint32_t tx) {
    const uint32_t sqr_up = std::max(kAv1TxW[tx], kAv1TxH[tx]);
    if (sqr_up == 64) return {0};
    if (sqr_up == 32) return {0, 9};
    if (sqr_up == 16) return std::vector<uint32_t>(kTypesAll, kTypesAll + 12);
    return std::vector<uint32_t>(kTypesAll, kTypesAll + 16);
}

enum class Regime { Realistic, DcOnly, Zero, MaxMag, Fuzz };
const char* regime_name(Regime r) {
    switch (r) {
        case Regime::Realistic: return "realistic";
        case Regime::DcOnly: return "dc-only";
        case Regime::Zero: return "zero";
        case Regime::MaxMag: return "max-mag";
        case Regime::Fuzz: return "fuzz";
    }
    return "?";
}

void fill_coeffs(int32_t* c, uint32_t tx, Regime rg, uint32_t bd, std::mt19937& rng) {
    const uint32_t iw = std::min(kAv1TxW[tx], 32u), ih = std::min(kAv1TxH[tx], 32u);
    const uint32_t n  = iw * ih;
    std::fill(c, c + n, 0);
    const int32_t lim = (1 << (bd + 7)) - 1;  // conformant dequantized range is ~bd+8 bits signed
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    switch (rg) {
        case Regime::Zero: break;
        case Regime::DcOnly: c[0] = static_cast<int32_t>(std::lround(nd(rng) * (lim / 64))); break;
        case Regime::MaxMag: c[0] = (rng() & 1) ? lim : -lim - 1;
            for (uint32_t i = 1; i < n; ++i) if (u(rng) < 0.02) c[i] = (rng() & 1) ? 255 : -255;
            break;
        case Regime::Realistic: {
            const double amp = (bd == 8 ? 900.0 : 3600.0);
            for (uint32_t r = 0; r < ih; ++r)
                for (uint32_t k = 0; k < iw; ++k) {
                    if (u(rng) < 0.6 && (r + k) > 0) continue;
                    double v = nd(rng) * amp / (1.0 + 0.7 * (r + k));
                    c[r * iw + k] = static_cast<int32_t>(std::lround(v));
                }
            break;
        }
        case Regime::Fuzz: {
            std::uniform_int_distribution<int32_t> d(-(1 << (bd + 9)), (1 << (bd + 9)));
            for (uint32_t i = 0; i < n; ++i) c[i] = (u(rng) < 0.5) ? d(rng) : 0;
            break;
        }
    }
}

struct Layout {
    uint32_t cols, rows, stride, plane_h;
};

Layout make_layout(uint32_t tx, uint32_t nblocks) {
    const uint32_t w = kAv1TxW[tx], h = kAv1TxH[tx];
    Layout l{};
    l.cols    = std::max(1u, std::min(nblocks, 2048u / w));
    l.rows    = (nblocks + l.cols - 1) / l.cols;
    l.stride  = l.cols * w + 13;  // deliberately odd, non-multiple-of-16 stride
    l.plane_h = l.rows * h + 3;
    return l;
}

template <typename Pixel>
bool run_case(MetalBackend& gpu, uint32_t tx, uint32_t bd, Regime rg, uint32_t nblocks, uint32_t seed,
              bool in_place, bool compare_simd) {
    const uint32_t w = kAv1TxW[tx], h = kAv1TxH[tx];
    const uint32_t ncoef = av1_tx_coeff_count(tx);
    const Layout   L     = make_layout(tx, nblocks);
    const size_t   plane = static_cast<size_t>(L.stride) * L.plane_h;
    const auto     types = legal_types(tx);
    const int32_t  pmax  = (1 << bd) - 1;
    std::mt19937   rng(seed);

    auto coef_buf = gpu.memory_manager().acquire(static_cast<size_t>(nblocks) * ncoef * sizeof(int32_t));
    auto desc_buf = gpu.memory_manager().acquire(static_cast<size_t>(nblocks) * sizeof(InvTxfmBlockDesc));
    auto pred_buf = gpu.memory_manager().acquire(plane * sizeof(Pixel));
    auto dst_buf  = gpu.memory_manager().acquire(plane * sizeof(Pixel));

    auto* coef  = coef_buf.as<int32_t>();
    auto* descs = desc_buf.as<InvTxfmBlockDesc>();
    auto* pred  = pred_buf.as<Pixel>();
    auto* dst   = in_place ? pred : dst_buf.as<Pixel>();

    // Predictor: textured + saturated patches (0 / max) to hit both clip rails.
    std::uniform_int_distribution<int32_t> pd(0, pmax);
    for (size_t i = 0; i < plane; ++i) {
        const uint32_t m = static_cast<uint32_t>(i % 97);
        pred[i] = static_cast<Pixel>(m < 6 ? 0 : (m < 12 ? pmax : pd(rng)));
    }
    std::vector<Pixel> pred_copy(pred, pred + plane);
    if (!in_place) std::fill(dst, dst + plane, static_cast<Pixel>(0x5A));
    std::vector<Pixel> ref_c(in_place ? pred_copy : std::vector<Pixel>(dst, dst + plane));
    std::vector<Pixel> ref_s(ref_c);

    for (uint32_t b = 0; b < nblocks; ++b) {
        descs[b].x            = (b % L.cols) * w;
        descs[b].y            = (b / L.cols) * h;
        descs[b].tx_type      = types[rng() % types.size()];
        descs[b].coeff_offset = b * ncoef;
        fill_coeffs(coef + static_cast<size_t>(b) * ncoef, tx, rg, bd, rng);
    }

    // CPU references (C always; SIMD for conformant regimes).
    for (int impl = 0; impl < (compare_simd ? 2 : 1); ++impl) {
        auto& ref = impl == 0 ? ref_c : ref_s;
        for (uint32_t b = 0; b < nblocks; ++b) {
            const size_t off = static_cast<size_t>(descs[b].y) * L.stride + descs[b].x;
            const int32_t* cb = coef + static_cast<size_t>(b) * ncoef;
            if constexpr (sizeof(Pixel) == 1) {
                mav1_ref_inv_txfm_add_u8(cb, reinterpret_cast<const uint8_t*>(pred_copy.data()) + off,
                                         static_cast<int>(L.stride), reinterpret_cast<uint8_t*>(ref.data()) + off,
                                         static_cast<int>(L.stride), static_cast<int>(tx),
                                         static_cast<int>(descs[b].tx_type), impl);
            } else {
                mav1_ref_inv_txfm_add_u16(cb, reinterpret_cast<const uint16_t*>(pred_copy.data()) + off,
                                          static_cast<int>(L.stride), reinterpret_cast<uint16_t*>(ref.data()) + off,
                                          static_cast<int>(L.stride), static_cast<int>(tx),
                                          static_cast<int>(descs[b].tx_type), static_cast<int>(bd), impl);
            }
        }
    }

    InvTxfmBatch batch{tx, 0, nblocks};
    std::vector<Pixel> first;
    for (int rep = 0; rep < 2; ++rep) {
        if (in_place) std::memcpy(pred, pred_copy.data(), plane * sizeof(Pixel));
        else std::fill(dst, dst + plane, static_cast<Pixel>(0x5A));
        if (!gpu.dispatch_inv_txfm_add(&batch, 1, bd, coef_buf, desc_buf, pred_buf, L.stride,
                                       in_place ? pred_buf : dst_buf, L.stride)) {
            std::fprintf(stderr, "  [FAIL] dispatch failed tx=%s\n", kTxName[tx]);
            ++g_failures;
            return false;
        }
        if (rep == 0) first.assign(dst, dst + plane);
        else if (!std::equal(first.begin(), first.end(), dst)) {
            std::fprintf(stderr, "  [FAIL] non-deterministic GPU output tx=%s\n", kTxName[tx]);
            ++g_failures;
            return false;
        }
    }

    for (int impl = 0; impl < (compare_simd ? 2 : 1); ++impl) {
        const auto& ref = impl == 0 ? ref_c : ref_s;
        for (size_t i = 0; i < plane; ++i) {
            if (dst[i] != ref[i]) {
                const uint32_t x = static_cast<uint32_t>(i % L.stride), y = static_cast<uint32_t>(i / L.stride);
                const uint32_t b = (y / h) * L.cols + (x / w);
                std::fprintf(stderr,
                             "  [FAIL] %u-bit tx=%s regime=%s n=%u %s: (%u,%u) gpu=%d %s=%d block=%u type=%u\n",
                             bd, kTxName[tx], regime_name(rg), nblocks, in_place ? "in-place" : "",
                             x, y, int(dst[i]), impl == 0 ? "svt_c" : "svt_simd", int(ref[i]), b,
                             b < nblocks ? descs[b].tx_type : 99u);
                ++g_failures;
                return false;
            }
        }
    }
    ++g_passed;
    return true;
}

// Mixed sizes in one command buffer, sharing one coefficient + descriptor buffer.
bool run_multi_size(MetalBackend& gpu, uint32_t bd) {
    const uint32_t sizes[] = {0, 1, 2, 3, 4, 5, 6, 13, 14, 15, 16, 17, 18};
    const uint32_t stride = 2048 + 7, plane_h = 64 * 13 + 5;
    const size_t   plane  = static_cast<size_t>(stride) * plane_h;
    const uint32_t per    = 9;
    std::mt19937   rng(777 + bd);
    std::vector<InvTxfmBatch> batches;
    uint32_t total_desc = 0, total_coef = 0;
    for (uint32_t tx : sizes) { total_desc += per; total_coef += per * av1_tx_coeff_count(tx); }
    auto coef_buf = gpu.memory_manager().acquire(total_coef * sizeof(int32_t));
    auto desc_buf = gpu.memory_manager().acquire(total_desc * sizeof(InvTxfmBlockDesc));
    auto pred_buf = gpu.memory_manager().acquire(plane * 2);
    auto dst_buf  = gpu.memory_manager().acquire(plane * 2);
    auto* descs   = desc_buf.as<InvTxfmBlockDesc>();
    auto* coef    = coef_buf.as<int32_t>();
    const int32_t pmax = (1 << bd) - 1;
    for (size_t i = 0; i < plane; ++i) {
        const int v = static_cast<int>(rng() % (pmax + 1));
        if (bd == 8) pred_buf.as<uint8_t>()[i] = static_cast<uint8_t>(v);
        else pred_buf.as<uint16_t>()[i] = static_cast<uint16_t>(v);
    }
    uint32_t d = 0, co = 0;
    for (uint32_t si = 0; si < std::size(sizes); ++si) {
        const uint32_t tx = sizes[si];
        batches.push_back({tx, d, per});
        const auto types = legal_types(tx);
        for (uint32_t k = 0; k < per; ++k, ++d) {
            descs[d] = {k * 64u * 2u + (k & 1u) * 64u, si * 64u, types[rng() % types.size()], co};
            descs[d].x = k * 128u + 3u;  // unaligned x
            fill_coeffs(coef + co, tx, Regime::Realistic, bd, rng);
            co += av1_tx_coeff_count(tx);
        }
    }
    if (bd == 8) std::memset(dst_buf.data(), 0, plane);
    else std::memset(dst_buf.data(), 0, plane * 2);
    std::vector<uint16_t> ref(plane, 0);
    std::vector<uint8_t>  ref8(plane, 0);
    for (uint32_t i = 0; i < total_desc; ++i) {
        uint32_t tx = 0;
        for (const auto& bt : batches) if (i >= bt.first_desc && i < bt.first_desc + bt.num_blocks) tx = bt.tx_size;
        const size_t off = static_cast<size_t>(descs[i].y) * stride + descs[i].x;
        if (bd == 8)
            mav1_ref_inv_txfm_add_u8(coef + descs[i].coeff_offset, pred_buf.as<uint8_t>() + off, stride,
                                     ref8.data() + off, stride, tx, descs[i].tx_type, MAV1_REF_IMPL_C);
        else
            mav1_ref_inv_txfm_add_u16(coef + descs[i].coeff_offset, pred_buf.as<uint16_t>() + off, stride,
                                      ref.data() + off, stride, tx, descs[i].tx_type, bd, MAV1_REF_IMPL_C);
    }
    if (!gpu.dispatch_inv_txfm_add(batches.data(), static_cast<uint32_t>(batches.size()), bd, coef_buf, desc_buf,
                                   pred_buf, stride, dst_buf, stride)) {
        std::fprintf(stderr, "  [FAIL] multi-size dispatch failed\n");
        ++g_failures;
        return false;
    }
    for (size_t i = 0; i < plane; ++i) {
        const int g = bd == 8 ? dst_buf.as<uint8_t>()[i] : dst_buf.as<uint16_t>()[i];
        const int r = bd == 8 ? ref8[i] : ref[i];
        if (g != r) {
            std::fprintf(stderr, "  [FAIL] multi-size %u-bit mismatch at %zu: gpu=%d ref=%d\n", bd, i, g, r);
            ++g_failures;
            return false;
        }
    }
    ++g_passed;
    return true;
}

}  // namespace

int main() {
    MetalBackend gpu;
    if (!gpu.initialize()) {
        std::fprintf(stderr, "Metal backend init failed\n");
        return 1;
    }
    std::printf("MetalAV1 reconstruction core: normative AV1 inverse transform + recon bit-exactness\n");
    const Regime regimes[] = {Regime::Realistic, Regime::DcOnly, Regime::Zero, Regime::MaxMag, Regime::Fuzz};
    uint32_t seed = 1;
    for (uint32_t bd : {8u, 10u}) {
        for (uint32_t tx = 0; tx < 19; ++tx) {
            const int before = g_failures;
            for (Regime rg : regimes) {
                // Max-magnitude and fuzz inputs can push intermediates outside the ranges AV1
                // requires of conformant bitstreams, where decoders (dav1d NEON) legitimately
                // differ: those regimes are checked against the normative C only.
                const bool simd = rg != Regime::Fuzz && rg != Regime::MaxMag;
                for (uint32_t n : {1u, 37u, 600u}) {
                    if (bd == 8) run_case<uint8_t>(gpu, tx, bd, rg, n, seed++, false, simd);
                    else run_case<uint16_t>(gpu, tx, bd, rg, n, seed++, false, simd);
                }
            }
            if (bd == 8) run_case<uint8_t>(gpu, tx, bd, Regime::Realistic, 64, seed++, true, true);
            else run_case<uint16_t>(gpu, tx, bd, Regime::Realistic, 64, seed++, true, true);
            std::printf("  [%s] %2u-bit TX_%-5s (%2zu tx types)\n", g_failures == before ? "PASS" : "FAIL", bd,
                        kTxName[tx], legal_types(tx).size());
        }
        const int before_multi = g_failures;
        run_multi_size(gpu, bd);
        std::printf("  [%s] %2u-bit multi-size single submission\n", g_failures == before_multi ? "PASS" : "FAIL", bd);
    }
    std::printf("\nRecon tests: %d passed, %d failed\n", g_passed, g_failures);
    return g_failures == 0 ? 0 : 1;
}
