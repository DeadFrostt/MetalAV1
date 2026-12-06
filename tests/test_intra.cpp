// Bit-exactness tests for the Metal AV1 non-directional intra predictors (src/metal/av1_intra.metal).
// Every TxSize (19) x {DC, DC_TOP, DC_LEFT, DC_128, V, H, SMOOTH, SMOOTH_V, SMOOTH_H, PAETH} x
// {8-bit, 10-bit} x edge regimes (random, flat, extremes 0/max, gradients that stress Paeth ties)
// must match SVT-AV1's C predictors AND the NEON predictors SVT-AV1 dispatches at runtime.
#include "metalav1/metal_backend.h"
#include "metalav1/svt_recon_ref.h"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace metalav1;

namespace {

int g_failures = 0, g_passed = 0;

struct ModeCase {
    uint32_t mode, have_left, have_above;
    const char* name;
};
constexpr ModeCase kModes[] = {
    {0, 1, 1, "DC"},     {0, 0, 1, "DC_TOP"},   {0, 1, 0, "DC_LEFT"},  {0, 0, 0, "DC_128"},
    {1, 0, 0, "V"},      {2, 0, 0, "H"},        {9, 0, 0, "SMOOTH"},   {10, 0, 0, "SMOOTH_V"},
    {11, 0, 0, "SMOOTH_H"}, {12, 0, 0, "PAETH"},
};
constexpr const char* kTxName[19] = {"4x4",   "8x8",   "16x16", "32x32", "64x64", "4x8",  "8x4",
                                     "8x16",  "16x8",  "16x32", "32x16", "32x64", "64x32", "4x16",
                                     "16x4",  "8x32",  "32x8",  "16x64", "64x16"};

void fill_edge(uint16_t* e, uint32_t n, uint32_t regime, uint32_t pmax, std::mt19937& rng) {
    std::uniform_int_distribution<uint32_t> d(0, pmax);
    const uint32_t base = d(rng);
    for (uint32_t i = 0; i < n; ++i) {
        switch (regime) {
            case 0: e[i] = static_cast<uint16_t>(d(rng)); break;                       // random
            case 1: e[i] = static_cast<uint16_t>(base); break;                         // flat
            case 2: e[i] = static_cast<uint16_t>((rng() & 1) ? pmax : 0); break;       // extremes
            default: e[i] = static_cast<uint16_t>(std::min<uint32_t>(pmax, (base + i * 3) % (pmax + 1))); break;  // ramp
        }
    }
}

// Paeth tie regime. With a = L - TL and b = T - TL, Paeth's distances are p_left = |b|,
// p_top = |a|, p_top_left = |a + b|. The L-vs-T tie (|a| == |b|, L != T) always has TL strictly
// closer, so it is unobservable; the T-vs-TL tie is reachable when b == -2a. This regime builds
// above[i] = TL - 2 d_i, left[i] = TL + d_i, hitting that tie wherever d_row == d_col.
void fill_paeth_ties(uint16_t* e, uint32_t w, uint32_t h, uint32_t pmax, std::mt19937& rng) {
    const int mid = static_cast<int>(pmax / 2);
    const int span = static_cast<int>(pmax / 6);
    e[0] = static_cast<uint16_t>(mid);
    std::vector<int> d(std::max(w, h));
    for (auto& v : d) v = static_cast<int>(rng() % 9) - 4;  // small set => many equal pairs
    for (auto& v : d) v *= std::max(1, span / 8);
    for (uint32_t i = 0; i < w; ++i) e[1 + i] = static_cast<uint16_t>(mid - 2 * d[i]);
    for (uint32_t i = 0; i < h; ++i) e[1 + w + i] = static_cast<uint16_t>(mid + d[i]);
}

bool run_case(MetalBackend& gpu, uint32_t tx, uint32_t bd, uint32_t regime, uint32_t seed) {
    const uint32_t w = kAv1TxW[tx], h = kAv1TxH[tx], pmax = (1u << bd) - 1u, psz = bd == 8 ? 1 : 2;
    const uint32_t nmodes = static_cast<uint32_t>(std::size(kModes));
    const uint32_t reps = 6;  // blocks per mode
    const uint32_t nblocks = nmodes * reps;
    const uint32_t edge_len = 1 + w + h;
    const uint32_t cols = std::max(1u, 1024u / w);
    const uint32_t stride = cols * w + 5;  // odd stride
    const uint32_t rows = (nblocks + cols - 1) / cols;
    const size_t plane = static_cast<size_t>(stride) * rows * h;
    std::mt19937 rng(seed);

    auto edges = gpu.memory_manager().acquire(static_cast<size_t>(nblocks) * edge_len * 2);
    auto descs = gpu.memory_manager().acquire(nblocks * sizeof(IntraBlockDesc));
    auto dst   = gpu.memory_manager().acquire(plane * psz);
    std::memset(dst.data(), 0xA5, plane * psz);
    std::vector<uint8_t> ref_c(plane * psz, 0xA5), ref_s(plane * psz, 0xA5);

    for (uint32_t b = 0; b < nblocks; ++b) {
        const ModeCase& m = kModes[b % nmodes];
        auto& d = descs.as<IntraBlockDesc>()[b];
        d = {(b % cols) * w, (b / cols) * h, m.mode | (m.have_left << 8) | (m.have_above << 9), b * edge_len};
        uint16_t* e = edges.as<uint16_t>() + d.edge_offset;
        if (regime == 4) fill_paeth_ties(e, w, h, pmax, rng);
        else fill_edge(e, edge_len, regime, pmax, rng);
        for (int impl = 0; impl < 2; ++impl) {
            auto& ref = impl == 0 ? ref_c : ref_s;
            void* out = ref.data() + (static_cast<size_t>(d.y) * stride + d.x) * psz;
            mav1_ref_intra_pred(static_cast<int>(m.mode), static_cast<int>(m.have_left),
                                static_cast<int>(m.have_above), static_cast<int>(tx), e + 1, e + 1 + w, out,
                                static_cast<int>(stride), static_cast<int>(bd), impl);
        }
    }
    InvTxfmBatch batch{tx, 0, nblocks};
    if (!gpu.dispatch_intra_pred(&batch, 1, bd, edges, descs, dst, stride)) {
        std::fprintf(stderr, "  [FAIL] dispatch failed\n");
        ++g_failures;
        return false;
    }
    for (int impl = 0; impl < 2; ++impl) {
        const auto& ref = impl == 0 ? ref_c : ref_s;
        for (size_t i = 0; i < plane; ++i) {
            const int g = psz == 1 ? dst.as<uint8_t>()[i] : dst.as<uint16_t>()[i];
            const int r = psz == 1 ? ref[i] : reinterpret_cast<const uint16_t*>(ref.data())[i];
            if (g != r) {
                const uint32_t x = static_cast<uint32_t>(i % stride), y = static_cast<uint32_t>(i / stride);
                const uint32_t b = (y / h) * cols + x / w;
                std::fprintf(stderr, "  [FAIL] %u-bit %s regime %u mode %s (%u,%u): gpu=%d %s=%d\n", bd, kTxName[tx],
                             regime, kModes[b % nmodes].name, x, y, g, impl ? "svt_neon" : "svt_c", r);
                ++g_failures;
                return false;
            }
        }
    }
    ++g_passed;
    return true;
}

// ---------------- Directional prediction ----------------
// All 8 base angles x 7 angle deltas (p_angle = base + 3 * delta). Upsampling is exercised only
// where AV1 permits it (use_intra_edge_upsample: 0 < |d| < 40 and w + h <= 16).
bool run_dr_case(MetalBackend& gpu, uint32_t tx, uint32_t bd, uint32_t seed) {
    const uint32_t w = kAv1TxW[tx], h = kAv1TxH[tx], pmax = (1u << bd) - 1u, psz = bd == 8 ? 1 : 2;
    std::vector<uint32_t> angles;
    for (int base : {45, 67, 90, 113, 135, 157, 180, 203})
        for (int d = -3; d <= 3; ++d) angles.push_back(static_cast<uint32_t>(base + 3 * d));
    std::mt19937 rng(seed);
    std::vector<IntraDrBlockDesc> list;
    for (uint32_t a : angles) {
        const int da = std::abs(static_cast<int>(a) - 90), dl = std::abs(static_cast<int>(a) - 180);
        const bool ua_ok = a < 180 && da > 0 && da < 40 && w + h <= 16;
        const bool ul_ok = a > 90 && dl > 0 && dl < 40 && w + h <= 16;
        for (uint32_t ua = 0; ua <= (ua_ok ? 1u : 0u); ++ua)
            for (uint32_t ul = 0; ul <= (ul_ok ? 1u : 0u); ++ul)
                for (uint32_t rep = 0; rep < 2; ++rep) list.push_back({0, 0, a | (ua << 9) | (ul << 10), 0});
    }
    const uint32_t n = static_cast<uint32_t>(list.size());
    const uint32_t cols = std::max(1u, 1024u / w), stride = cols * w + 3, rows = (n + cols - 1) / cols;
    const size_t plane = static_cast<size_t>(stride) * rows * h;
    auto edges = gpu.memory_manager().acquire(static_cast<size_t>(n) * 2 * kIntraEdgeSide * 2);
    auto descs = gpu.memory_manager().acquire(n * sizeof(IntraDrBlockDesc));
    auto dst = gpu.memory_manager().acquire(plane * psz);
    std::memset(dst.data(), 0x3C, plane * psz);
    std::vector<uint8_t> ref_c(plane * psz, 0x3C), ref_s(plane * psz, 0x3C);
    std::uniform_int_distribution<uint32_t> pd(0, pmax);
    for (uint32_t b = 0; b < n; ++b) {
        IntraDrBlockDesc d = list[b];
        d.x = (b % cols) * w;
        d.y = (b / cols) * h;
        d.edge_offset = b * 2 * kIntraEdgeSide;
        descs.as<IntraDrBlockDesc>()[b] = d;
        uint16_t* e = edges.as<uint16_t>() + d.edge_offset;
        const bool smooth = (b & 3) == 0;  // some smooth edges (exercise interpolation, not just noise)
        for (uint32_t i = 0; i < 2 * kIntraEdgeSide; ++i)
            e[i] = static_cast<uint16_t>(smooth ? (pmax / 3 + (i % kIntraEdgeSide) * 2) % (pmax + 1) : pd(rng));
        e[kIntraEdgeSide + kIntraEdgeOrigin - 1] = e[kIntraEdgeOrigin - 1];  // shared top-left
        const uint16_t* above = e + kIntraEdgeOrigin;
        const uint16_t* left = e + kIntraEdgeSide + kIntraEdgeOrigin;
        for (int impl = 0; impl < 2; ++impl) {
            auto& ref = impl == 0 ? ref_c : ref_s;
            mav1_ref_intra_dr(static_cast<int>(tx), static_cast<int>(d.angle_ups & 0x1FF),
                              static_cast<int>((d.angle_ups >> 9) & 1), static_cast<int>((d.angle_ups >> 10) & 1),
                              above, left, ref.data() + (static_cast<size_t>(d.y) * stride + d.x) * psz,
                              static_cast<int>(stride), static_cast<int>(bd), impl);
        }
    }
    InvTxfmBatch batch{tx, 0, n};
    if (!gpu.dispatch_intra_dr(&batch, 1, bd, edges, descs, dst, stride)) {
        std::fprintf(stderr, "  [FAIL] dr dispatch failed\n");
        ++g_failures;
        return false;
    }
    for (int impl = 0; impl < 2; ++impl) {
        const auto& ref = impl == 0 ? ref_c : ref_s;
        for (size_t i = 0; i < plane; ++i) {
            const int g = psz == 1 ? dst.as<uint8_t>()[i] : dst.as<uint16_t>()[i];
            const int r = psz == 1 ? ref[i] : reinterpret_cast<const uint16_t*>(ref.data())[i];
            if (g != r) {
                const uint32_t x = static_cast<uint32_t>(i % stride), y = static_cast<uint32_t>(i / stride);
                const uint32_t b = (y / h) * cols + x / w;
                std::fprintf(stderr, "  [FAIL] %u-bit %s directional angle=%u ua=%u ul=%u (%u,%u): gpu=%d %s=%d\n", bd,
                             kTxName[tx], list[b].angle_ups & 0x1FF, (list[b].angle_ups >> 9) & 1,
                             (list[b].angle_ups >> 10) & 1, x % w, y % h, g, impl ? "svt_neon" : "svt_c", r);
                ++g_failures;
                return false;
            }
        }
    }
    ++g_passed;
    return true;
}

// ---------------- Edge preparation ----------------
bool run_edge_prep_case(MetalBackend& gpu, uint32_t bd, uint32_t seed) {
    const uint32_t n = 400, pmax = (1u << bd) - 1u;
    std::mt19937 rng(seed);
    auto edges = gpu.memory_manager().acquire(static_cast<size_t>(n) * 2 * kIntraEdgeSide * 2);
    auto ops = gpu.memory_manager().acquire(n * sizeof(IntraEdgeOpsDesc));
    std::uniform_int_distribution<uint32_t> pd(0, pmax);
    std::vector<uint16_t> ref_c(static_cast<size_t>(n) * 2 * kIntraEdgeSide), ref_s;
    for (uint32_t b = 0; b < n; ++b) {
        IntraEdgeOpsDesc o{};
        o.edge_offset = b * 2 * kIntraEdgeSide;
        o.corner = static_cast<uint8_t>(rng() & 1);
        o.ab_le = static_cast<uint8_t>(rng() & 1);
        o.strength_above = static_cast<uint8_t>(rng() % 4);
        o.strength_left = static_cast<uint8_t>(rng() % 4);
        o.n_filt_above = static_cast<uint16_t>((rng() % 5 == 0) ? 0 : 2 + rng() % 128);  // <= 129 incl. ab_le
        o.n_filt_left = static_cast<uint16_t>((rng() % 5 == 0) ? 0 : 2 + rng() % 128);
        o.n_up_above = static_cast<uint16_t>((rng() % 3 == 0) ? 4 * (1 + rng() % 4) : 0);  // <= MAX_UPSAMPLE_SZ
        o.n_up_left = static_cast<uint16_t>((rng() % 3 == 0) ? 4 * (1 + rng() % 4) : 0);
        ops.as<IntraEdgeOpsDesc>()[b] = o;
        uint16_t* e = edges.as<uint16_t>() + o.edge_offset;
        for (uint32_t i = 0; i < 2 * kIntraEdgeSide; ++i) e[i] = static_cast<uint16_t>(pd(rng));
        e[kIntraEdgeSide + kIntraEdgeOrigin - 1] = e[kIntraEdgeOrigin - 1];
        std::copy(e, e + 2 * kIntraEdgeSide, ref_c.begin() + o.edge_offset);
    }
    ref_s = ref_c;
    for (uint32_t b = 0; b < n; ++b) {
        const IntraEdgeOpsDesc& o = ops.as<IntraEdgeOpsDesc>()[b];
        for (int impl = 0; impl < 2; ++impl) {
            uint16_t* e = (impl == 0 ? ref_c : ref_s).data() + o.edge_offset;
            mav1_ref_intra_edge_prep(e + kIntraEdgeOrigin, e + kIntraEdgeSide + kIntraEdgeOrigin, o.corner, o.ab_le,
                                     o.strength_above, o.strength_left, o.n_filt_above, o.n_filt_left, o.n_up_above,
                                     o.n_up_left, static_cast<int>(bd), impl);
        }
    }
    if (!gpu.dispatch_intra_edge_prep(n, bd, edges, ops)) {
        std::fprintf(stderr, "  [FAIL] edge prep dispatch failed\n");
        ++g_failures;
        return false;
    }
    for (int impl = 0; impl < 2; ++impl) {
        const auto& ref = impl == 0 ? ref_c : ref_s;
        for (size_t i = 0; i < ref.size(); ++i) {
            const size_t b = i / (2 * kIntraEdgeSide), k = i % (2 * kIntraEdgeSide);
            if (impl == 1) {
                // SVT's NEON upsample writes a whole vector: samples past the defined output
                // [-2, 2*sz-2] are scratch (never read by directional prediction). Compare the
                // defined range only for NEON; the C comparison above stays strict everywhere.
                const IntraEdgeOpsDesc& o = ops.as<IntraEdgeOpsDesc>()[b];
                const int idx = static_cast<int>(k % kIntraEdgeSide) - static_cast<int>(kIntraEdgeOrigin);
                const uint32_t nu = k < kIntraEdgeSide ? o.n_up_above : o.n_up_left;
                if (nu && idx > static_cast<int>(2 * nu) - 2) continue;
            }
            if (edges.as<uint16_t>()[i] != ref[i]) {
                std::fprintf(stderr, "  [FAIL] %u-bit edge prep block %zu %s[%d]: gpu=%u %s=%u\n", bd, b,
                             k < kIntraEdgeSide ? "above" : "left",
                             static_cast<int>(k % kIntraEdgeSide) - static_cast<int>(kIntraEdgeOrigin),
                             edges.as<uint16_t>()[i], impl ? "svt_neon" : "svt_c", ref[i]);
                ++g_failures;
                return false;
            }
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
    std::printf("MetalAV1 intra prediction (non-directional) bit-exactness vs SVT-AV1 C + NEON\n");
    uint32_t seed = 11;
    for (uint32_t bd : {8u, 10u}) {
        for (uint32_t tx = 0; tx < 19; ++tx) {
            const int before = g_failures;
            for (uint32_t regime = 0; regime < 5; ++regime) run_case(gpu, tx, bd, regime, seed++);
            std::printf("  [%s] %2u-bit TX_%-5s (10 modes x 5 edge regimes)\n", g_failures == before ? "PASS" : "FAIL",
                        bd, kTxName[tx]);
        }
    }
    for (uint32_t bd : {8u, 10u}) {
        for (uint32_t tx = 0; tx < 19; ++tx) {
            const int before = g_failures;
            run_dr_case(gpu, tx, bd, seed++);
            std::printf("  [%s] %2u-bit TX_%-5s directional (56 angles, legal upsampling)\n",
                        g_failures == before ? "PASS" : "FAIL", bd, kTxName[tx]);
        }
        const int before = g_failures;
        for (int k = 0; k < 4; ++k) run_edge_prep_case(gpu, bd, seed++);
        std::printf("  [%s] %2u-bit edge prep (corner / 3 filter strengths / upsample, 1600 random op sets)\n",
                    g_failures == before ? "PASS" : "FAIL", bd);
    }
    std::printf("\nIntra tests: %d passed, %d failed\n", g_passed, g_failures);
    return g_failures == 0 ? 0 : 1;
}
