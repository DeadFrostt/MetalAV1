// Bit-exactness of the Arm NEON / DotProd kernels added in the M4 speed audit:
//   - svt_aom_sad<W>x<H>_neon_dotprod and x4d vs SVT's C reference
//   - svt_av1_compute_stats_neon_dotprod (Wiener stats) vs C, 7x7 and 5x5, tile/tail/border sizes
//   - svt_compute_mean_8x8_neon / mean-square / initialize_buffer_32bits_neon vs C
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "metalav1/svt_recon_ref.h"

namespace {
const int kSizes[][2] = {{16, 4},   {16, 8},   {16, 16}, {16, 32},  {16, 64},  {32, 8},   {32, 16}, {32, 32},
                         {32, 64},  {64, 16},  {64, 32}, {64, 64},  {64, 128}, {128, 64}, {128, 128}};

int fill_pattern(std::vector<uint8_t>& v, std::mt19937& rng, int pattern) {
    for (auto& x : v) {
        switch (pattern) {
        case 0: x = 0; break;
        case 1: x = 255; break;
        case 2: x = (uint8_t)(rng() & 255); break;
        case 3: x = (uint8_t)((rng() % 3 == 0) ? 0 : 255); break;
        default: x = (uint8_t)((rng() & 1) ? 255 : 0); break;
        }
    }
    return 0;
}
}  // namespace

int main() {
    mav1_ref_setup_rtcd(1);
    std::mt19937 rng(0xC0FFEE11u);
    unsigned long long checks = 0, mismatches = 0;

    // SAD and SADx4D
    for (const auto& wh : kSizes) {
        const int w = wh[0], h = wh[1];
        for (int pattern = 0; pattern < 5; ++pattern) {
            for (int variant = 0; variant < 3; ++variant) {
                const int ss = w + 8 + variant * 7;
                const int rs = w + 13 + variant * 11;
                const int off = variant * 3;
                std::vector<uint8_t> src((size_t)(ss * (h + 4)) + 64);
                fill_pattern(src, rng, pattern);
                std::vector<std::vector<uint8_t>> refs(4);
                const uint8_t* ref_ptrs[4];
                for (int r = 0; r < 4; ++r) {
                    refs[r].assign((size_t)(rs * (h + 4)) + 64, 0);
                    fill_pattern(refs[r], rng, (pattern + r) % 5);
                    ref_ptrs[r] = refs[r].data() + off + r;
                }
                uint32_t out_c = 0, out_dp = 0;
                if (mav1_ref_sad_dotprod(src.data() + off, ss, ref_ptrs[0], rs, w, h, &out_c, &out_dp) != 0) {
                    std::printf("FAIL: unsupported SAD size %dx%d\n", w, h);
                    return 1;
                }
                ++checks;
                if (out_c != out_dp) {
                    ++mismatches;
                    if (mismatches < 8)
                        std::printf("mismatch SAD %dx%d pattern=%d var=%d: c=%u dp=%u\n", w, h, pattern, variant, out_c,
                                    out_dp);
                }
                uint32_t c4[4] = {0}, dp4[4] = {0};
                if (mav1_ref_sadx4d_dotprod(src.data() + off, ss, ref_ptrs, rs, w, h, c4, dp4) != 0) {
                    std::printf("FAIL: unsupported SADx4D size %dx%d\n", w, h);
                    return 1;
                }
                checks += 4;
                for (int r = 0; r < 4; ++r) {
                    if (c4[r] != dp4[r]) {
                        ++mismatches;
                        if (mismatches < 8)
                            std::printf("mismatch SADx4D %dx%d pattern=%d var=%d r=%d: c=%u dp=%u\n", w, h, pattern,
                                        variant, r, c4[r], dp4[r]);
                    }
                }
            }
        }
    }

    // svt_nxm_sad_kernel (arbitrary WxH, including widths 4/8/24/40/48/56/128 and odd heights)
    {
        const int nw[] = {4, 8, 16, 24, 32, 40, 48, 56, 64, 128};
        const int nh[] = {1, 2, 3, 4, 8, 16, 17, 32, 64, 128};
        for (int w : nw) {
            for (int h : nh) {
                const int ss = w + 7, rs = w + 11;
                std::vector<uint8_t> src((size_t)ss * (h + 2) + 32);
                std::vector<uint8_t> ref((size_t)rs * (h + 2) + 32);
                for (int pattern = 0; pattern < 4; ++pattern) {
                    fill_pattern(src, rng, pattern);
                    fill_pattern(ref, rng, (pattern + 2) % 5);
                    uint32_t c = 0, dp = 0;
                    if (mav1_ref_nxm_sad_dotprod(src.data() + 1, ss, ref.data() + 2, rs, w, h, &c, &dp) != 0) {
                        std::printf("FAIL: nxm_sad unsupported %dx%d\n", w, h);
                        return 1;
                    }
                    ++checks;
                    if (c != dp) {
                        ++mismatches;
                        if (mismatches < 8)
                            std::printf("mismatch nxm_sad %dx%d pattern=%d: c=%u dp=%u\n", w, h, pattern, c, dp);
                    }
                }
            }
        }
    }

    // Wiener stats
    const int dims[][2] = {{1, 1}, {3, 5}, {5, 3}, {15, 17}, {16, 1}, {17, 9}, {32, 16}, {64, 16},
                           {127, 15}, {128, 16}, {129, 17}, {144, 33}, {256, 32}, {37, 64}};
    for (int win : {7, 5}) {
        const int hw = win >> 1;
        const int w2 = win * win;
        for (const auto& d : dims) {
            const int width = d[0], height = d[1];
            const int dstride = width + 2 * hw + 32 + (width & 7);
            const int sstride = width + 32 + (height & 7);
            const int hs = 7, vs = 5;
            const int d_rows = vs + height + hw + 8;
            const int s_rows = vs + height + 8;
            for (int pattern = 0; pattern < 4; ++pattern) {
                std::vector<uint8_t> dgd((size_t)dstride * d_rows + 64);
                std::vector<uint8_t> src((size_t)sstride * s_rows + 64);
                if (pattern == 0) {
                    std::fill(dgd.begin(), dgd.end(), 0);
                    std::fill(src.begin(), src.end(), 0);
                } else if (pattern == 1) {
                    std::fill(dgd.begin(), dgd.end(), 255);
                    std::fill(src.begin(), src.end(), 255);
                } else if (pattern == 2) {
                    std::fill(dgd.begin(), dgd.end(), 128);
                    std::fill(src.begin(), src.end(), 128);
                } else {
                    fill_pattern(dgd, rng, 2);
                    fill_pattern(src, rng, 2);
                }
                std::vector<int64_t> Mc(w2), Hc(w2 * w2), Md(w2), Hd(w2 * w2);
                const int diff = mav1_ref_compute_stats_dotprod(
                    win, dgd.data(), src.data(), hs, hs + width, vs, vs + height, dstride, sstride, Mc.data(),
                    Hc.data(), Md.data(), Hd.data());
                if (diff < 0) {
                    std::printf("FAIL: invalid compute_stats args\n");
                    return 1;
                }
                checks += (unsigned long long)(w2 + w2 * w2);
                if (diff) {
                    mismatches += (unsigned long long)diff;
                    if (mismatches < 8)
                        std::printf("mismatch compute_stats win=%d %dx%d pattern=%d: %d entries\n", win, width, height,
                                    pattern, diff);
                }
            }
        }
    }

    // Picture-analysis means and 32-bit buffer fill
    const int mdims[][2] = {{1, 1}, {4, 4}, {7, 5}, {8, 8}, {13, 9}, {16, 8}, {8, 16}, {32, 16}};
    for (const auto& d : mdims) {
        const int w = d[0], h = d[1], stride = w + 5;
        std::vector<uint8_t> block((size_t)stride * h + 16);
        for (int pattern = 0; pattern < 5; ++pattern) {
            fill_pattern(block, rng, pattern);
            uint64_t out[2] = {0, 0};
            const int diff = mav1_ref_compute_mean_dotprod(block.data() + 3, stride, w, h, out);
            checks += 2;
            if (diff) {
                mismatches += (unsigned long long)diff;
                if (mismatches < 8)
                    std::printf("mismatch mean %dx%d pattern=%d: diff=%d\n", w, h, pattern, diff);
            }
        }
    }
    for (uint32_t c128 = 0; c128 <= 8; ++c128) {
        for (uint32_t c32 = 0; c32 <= 7; ++c32) {
            for (uint32_t val : {0u, 0xFFFFFFFFu, 0x12345678u}) {
                const int diff = mav1_ref_initbuf_dotprod(c128, c32, val);
                ++checks;
                if (diff) {
                    ++mismatches;
                    if (mismatches < 8)
                        std::printf("mismatch initbuf count128=%u count32=%u val=%08x: diff=%d\n", c128, c32, val, diff);
                }
            }
        }
    }

    const int msizes[] = {0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 1024, 4097};
    for (int sz : msizes) {
        for (int mode = 0; mode < 2; ++mode) {
            const int diff = mav1_ref_mem_compare(sz, 0x5A, mode);
            ++checks;
            if (diff) {
                ++mismatches;
                if (mismatches < 8) std::printf("mismatch mem mode=%d size=%d: diff=%d\n", mode, sz, diff);
            }
        }
    }

    std::printf("%s: %llu kernel results checked (NEON/DotProd vs C), %llu mismatches\n", mismatches ? "FAIL" : "PASS",
                checks, mismatches);
    return (mismatches || !checks) ? 1 : 0;
}
