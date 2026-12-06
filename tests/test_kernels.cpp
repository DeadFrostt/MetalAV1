#include "metalav1/cpu_kernels.h"
#include "metalav1/metal_backend.h"
#include "metalav1/scheduler.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace metalav1;

namespace {

int g_failures = 0;
int g_passed   = 0;

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "  [FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__,  \
                         ##__VA_ARGS__);                                           \
            ++g_failures;                                                          \
            return false;                                                          \
        }                                                                          \
    } while (0)

void fill_textured_u8(uint8_t* dst, uint32_t w, uint32_t h, uint32_t stride, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            int grad = static_cast<int>((x * 3 + y * 5) & 255);
            int n    = dist(rng);
            dst[y * stride + x] = static_cast<uint8_t>((grad * 3 + n) >> 2);
        }
    }
}

void fill_textured_u16(uint16_t* dst, uint32_t w, uint32_t h, uint32_t stride, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 1023);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            int grad = static_cast<int>((x * 7 + y * 11) & 1023);
            int n    = dist(rng);
            dst[y * stride + x] = static_cast<uint16_t>((grad * 3 + n) >> 2);
        }
    }
}

bool test_batch_sad_and_ssd_u8(MetalBackend& gpu) {
    const uint32_t w      = 301;
    const uint32_t h      = 213;
    const uint32_t stride = 337;  // Intentionally odd/unaligned stride!

    auto src_buf = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h);
    auto ref_buf = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h);
    fill_textured_u8(src_buf.as<uint8_t>(), w, h, stride, 42);
    fill_textured_u8(ref_buf.as<uint8_t>(), w, h, stride, 99);

    FramePlaneViewU8 src_v{src_buf.as<uint8_t>(), w, h, stride};
    FramePlaneViewU8 ref_v{ref_buf.as<uint8_t>(), w, h, stride};

    const BlockSize sizes[] = {BlockSize::B8x8, BlockSize::B16x16, BlockSize::B32x32, BlockSize::B64x64};
    const uint32_t counts[] = {1, 7, 33, 257};

    std::mt19937 rng(1234);
    for (BlockSize bs : sizes) {
        const uint32_t B = static_cast<uint32_t>(bs);
        for (uint32_t n : counts) {
            auto pairs_buf = gpu.memory_manager().acquire(n * sizeof(BlockPairDesc));
            auto out_sad   = gpu.memory_manager().acquire(n * sizeof(uint32_t));
            auto out_ssd   = gpu.memory_manager().acquire(n * sizeof(uint64_t));

            auto* pairs = pairs_buf.as<BlockPairDesc>();
            std::uniform_int_distribution<uint32_t> dx(0, w - B);
            std::uniform_int_distribution<uint32_t> dy(0, h - B);
            for (uint32_t i = 0; i < n; ++i) {
                pairs[i] = BlockPairDesc{dx(rng), dy(rng), dx(rng), dy(rng)};
            }

            std::vector<uint32_t> sad_scalar(n), sad_neon(n);
            std::vector<uint64_t> ssd_scalar(n), ssd_neon(n);

            batch_sad_scalar_u8(src_v, ref_v, pairs, n, bs, sad_scalar.data());
            batch_sad_neon_u8(src_v, ref_v, pairs, n, bs, sad_neon.data(), 4);
            CHECK(gpu.dispatch_sad_u8(src_buf, stride, ref_buf, stride, pairs_buf, n, bs, out_sad),
                  "dispatch_sad_u8 failed for B=%u n=%u", B, n);

            batch_ssd_scalar_u8(src_v, ref_v, pairs, n, bs, ssd_scalar.data());
            batch_ssd_neon_u8(src_v, ref_v, pairs, n, bs, ssd_neon.data(), 4);
            CHECK(gpu.dispatch_ssd_u8(src_buf, stride, ref_buf, stride, pairs_buf, n, bs, out_ssd),
                  "dispatch_ssd_u8 failed for B=%u n=%u", B, n);

            const auto* sad_gpu = out_sad.as<uint32_t>();
            const auto* ssd_gpu = out_ssd.as<uint64_t>();
            for (uint32_t i = 0; i < n; ++i) {
                CHECK(sad_neon[i] == sad_scalar[i], "SAD u8 NEON mismatch B=%u i=%u: %u vs %u",
                      B, i, sad_neon[i], sad_scalar[i]);
                CHECK(sad_gpu[i] == sad_scalar[i], "SAD u8 Metal mismatch B=%u i=%u: %u vs %u",
                      B, i, sad_gpu[i], sad_scalar[i]);
                CHECK(ssd_neon[i] == ssd_scalar[i], "SSD u8 NEON mismatch B=%u i=%u: %llu vs %llu",
                      B, i, (unsigned long long)ssd_neon[i], (unsigned long long)ssd_scalar[i]);
                CHECK(ssd_gpu[i] == ssd_scalar[i], "SSD u8 Metal mismatch B=%u i=%u: %llu vs %llu",
                      B, i, (unsigned long long)ssd_gpu[i], (unsigned long long)ssd_scalar[i]);
            }
        }
    }
    return true;
}

bool test_batch_sad_and_ssd_u16_and_overflow(MetalBackend& gpu) {
    const uint32_t w      = 277;
    const uint32_t h      = 199;
    const uint32_t stride = 293;

    auto src_buf = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h * sizeof(uint16_t));
    auto ref_buf = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h * sizeof(uint16_t));
    fill_textured_u16(src_buf.as<uint16_t>(), w, h, stride, 7);
    fill_textured_u16(ref_buf.as<uint16_t>(), w, h, stride, 13);

    // Plant extreme 10-bit contrast block (0 vs 1023) at (0, 0) to test 64-bit SSD overflow!
    for (uint32_t y = 0; y < 64; ++y) {
        for (uint32_t x = 0; x < 64; ++x) {
            src_buf.as<uint16_t>()[y * stride + x] = 0;
            ref_buf.as<uint16_t>()[y * stride + x] = 1023;
        }
    }

    FramePlaneViewU16 src_v{src_buf.as<uint16_t>(), w, h, stride};
    FramePlaneViewU16 ref_v{ref_buf.as<uint16_t>(), w, h, stride};

    const BlockSize sizes[] = {BlockSize::B8x8, BlockSize::B16x16, BlockSize::B32x32, BlockSize::B64x64};
    std::mt19937 rng(9876);

    for (BlockSize bs : sizes) {
        const uint32_t B = static_cast<uint32_t>(bs);
        const uint32_t n = 129;

        auto pairs_buf = gpu.memory_manager().acquire(n * sizeof(BlockPairDesc));
        auto out_sad   = gpu.memory_manager().acquire(n * sizeof(uint32_t));
        auto out_ssd   = gpu.memory_manager().acquire(n * sizeof(uint64_t));

        auto* pairs = pairs_buf.as<BlockPairDesc>();
        pairs[0]    = BlockPairDesc{0, 0, 0, 0};  // Extreme 0 vs 1023 block
        std::uniform_int_distribution<uint32_t> dx(0, w - B);
        std::uniform_int_distribution<uint32_t> dy(0, h - B);
        for (uint32_t i = 1; i < n; ++i) {
            pairs[i] = BlockPairDesc{dx(rng), dy(rng), dx(rng), dy(rng)};
        }

        std::vector<uint32_t> sad_scalar(n), sad_neon(n);
        std::vector<uint64_t> ssd_scalar(n), ssd_neon(n);

        batch_sad_scalar_u16(src_v, ref_v, pairs, n, bs, sad_scalar.data());
        batch_sad_neon_u16(src_v, ref_v, pairs, n, bs, sad_neon.data(), 4);
        CHECK(gpu.dispatch_sad_u16(src_buf, stride, ref_buf, stride, pairs_buf, n, bs, out_sad),
              "dispatch_sad_u16 failed");

        batch_ssd_scalar_u16(src_v, ref_v, pairs, n, bs, ssd_scalar.data());
        batch_ssd_neon_u16(src_v, ref_v, pairs, n, bs, ssd_neon.data(), 4);
        CHECK(gpu.dispatch_ssd_u16(src_buf, stride, ref_buf, stride, pairs_buf, n, bs, out_ssd),
              "dispatch_ssd_u16 failed");

        const uint64_t expected_max_ssd = static_cast<uint64_t>(B) * B * 1023ull * 1023ull;
        CHECK(out_ssd.as<uint64_t>()[0] == expected_max_ssd,
              "10-bit max SSD mismatch B=%u: got %llu expected %llu",
              B, (unsigned long long)out_ssd.as<uint64_t>()[0], (unsigned long long)expected_max_ssd);

        for (uint32_t i = 0; i < n; ++i) {
            CHECK(sad_neon[i] == sad_scalar[i], "SAD u16 NEON mismatch B=%u i=%u", B, i);
            CHECK(out_sad.as<uint32_t>()[i] == sad_scalar[i], "SAD u16 Metal mismatch B=%u i=%u", B, i);
            CHECK(ssd_neon[i] == ssd_scalar[i], "SSD u16 NEON mismatch B=%u i=%u", B, i);
            CHECK(out_ssd.as<uint64_t>()[i] == ssd_scalar[i], "SSD u16 Metal mismatch B=%u i=%u", B, i);
        }
    }
    return true;
}

bool test_me_full_search_exact_and_edges(MetalBackend& gpu) {
    const uint32_t w      = 256;
    const uint32_t h      = 192;
    const uint32_t stride = 288;

    auto src_buf = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h);
    auto ref_buf = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h);
    fill_textured_u8(ref_buf.as<uint8_t>(), w, h, stride, 2026);

    // Construct src shifted by known ground-truth vector (dx=+7, dy=-5) from ref
    const int gt_dx = 7;
    const int gt_dy = -5;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            int rx = std::clamp(static_cast<int>(x) + gt_dx, 0, static_cast<int>(w - 1));
            int ry = std::clamp(static_cast<int>(y) + gt_dy, 0, static_cast<int>(h - 1));
            src_buf.as<uint8_t>()[y * stride + x] = ref_buf.as<uint8_t>()[ry * stride + rx];
        }
    }

    FramePlaneViewU8 src_v{src_buf.as<uint8_t>(), w, h, stride};
    FramePlaneViewU8 ref_v{ref_buf.as<uint8_t>(), w, h, stride};

    const BlockSize sizes[] = {BlockSize::B8x8, BlockSize::B16x16, BlockSize::B32x32, BlockSize::B64x64};
    const int radii[]       = {4, 10, 20};

    for (BlockSize bs : sizes) {
        const uint32_t B = static_cast<uint32_t>(bs);
        const uint32_t bx_cnt = w / B;
        const uint32_t by_cnt = h / B;
        const uint32_t n = bx_cnt * by_cnt;

        auto blk_buf = gpu.memory_manager().acquire(n * sizeof(SearchBlockDesc));
        auto out_buf = gpu.memory_manager().acquire(n * sizeof(MotionVectorResult));
        auto* blks   = blk_buf.as<SearchBlockDesc>();

        for (uint32_t by = 0; by < by_cnt; ++by) {
            for (uint32_t bx = 0; bx < bx_cnt; ++bx) {
                // Deliberately test non-zero centers that push edge blocks past frame boundaries
                int16_t cx = (bx == 0) ? -3 : ((bx + 1 == bx_cnt) ? 4 : 0);
                int16_t cy = (by == 0) ? -4 : ((by + 1 == by_cnt) ? 3 : 0);
                blks[by * bx_cnt + bx] = SearchBlockDesc{bx * B, by * B, cx, cy, 0};
            }
        }

        for (int R : radii) {
            std::vector<MotionVectorResult> mv_scalar(n), mv_neon(n), mv_svt(n);
            me_full_search_scalar_u8(src_v, ref_v, blks, n, bs, R, R, mv_scalar.data());
            me_full_search_neon_u8(src_v, ref_v, blks, n, bs, R, R, mv_neon.data(), 4);
            CHECK(gpu.dispatch_me_u8(src_buf, w, h, stride, ref_buf, stride, blk_buf, n, bs, R, R, out_buf),
                  "dispatch_me_u8 failed B=%u R=%d", B, R);

            const auto* mv_gpu = out_buf.as<MotionVectorResult>();
            for (uint32_t i = 0; i < n; ++i) {
                CHECK(mv_neon[i].sad == mv_scalar[i].sad &&
                      mv_neon[i].mvx == mv_scalar[i].mvx &&
                      mv_neon[i].mvy == mv_scalar[i].mvy,
                      "ME u8 NEON mismatch B=%u R=%d i=%u: (%d,%d,%u) vs (%d,%d,%u)",
                      B, R, i, mv_neon[i].mvx, mv_neon[i].mvy, mv_neon[i].sad,
                      mv_scalar[i].mvx, mv_scalar[i].mvy, mv_scalar[i].sad);
                CHECK(mv_gpu[i].sad == mv_scalar[i].sad &&
                      mv_gpu[i].mvx == mv_scalar[i].mvx &&
                      mv_gpu[i].mvy == mv_scalar[i].mvy,
                      "ME u8 Metal mismatch B=%u R=%d i=%u: (%d,%d,%u) vs (%d,%d,%u)",
                      B, R, i, mv_gpu[i].mvx, mv_gpu[i].mvy, mv_gpu[i].sad,
                      mv_scalar[i].mvx, mv_scalar[i].mvy, mv_scalar[i].sad);

                // For interior blocks when R >= 10, ground-truth shift (+7, -5) must yield SAD == 0!
                uint32_t bx = i % bx_cnt;
                uint32_t by = i / bx_cnt;
                if (R >= 10 && bx > 0 && bx + 1 < bx_cnt && by > 0 && by + 1 < by_cnt) {
                    CHECK(mv_gpu[i].sad == 0 && mv_gpu[i].mvx == gt_dx && mv_gpu[i].mvy == gt_dy,
                          "Ground truth shift not recovered B=%u R=%d i=%u: got (%d,%d,%u)",
                          B, R, i, mv_gpu[i].mvx, mv_gpu[i].mvy, mv_gpu[i].sad);
                }
            }

            if (has_svt_av1_baseline()) {
                me_full_search_svt_neon_u8(src_v, ref_v, blks, n, bs, R, R, mv_svt.data(), 4);
                for (uint32_t i = 0; i < n; ++i) {
                    CHECK(mv_svt[i].sad == mv_scalar[i].sad,
                          "SVT-AV1 NEON DotProd SAD mismatch B=%u R=%d i=%u: %u vs %u",
                          B, R, i, mv_svt[i].sad, mv_scalar[i].sad);
                }
            }
        }
    }
    return true;
}

bool test_me_full_search_u16_and_fallback(MetalBackend& gpu) {
    // 64x64 with R=24 forces tile_elems = (64+48)^2 = 12,544 > kRefTileMaxElemsU16 (6,144),
    // verifying BOTH the threadgroup-tiled path (16x16 R=8) AND device-memory fallback path (64x64 R=24)!
    const uint32_t w      = 256;
    const uint32_t h      = 192;
    const uint32_t stride = 272;

    auto src_buf = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h * sizeof(uint16_t));
    auto ref_buf = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h * sizeof(uint16_t));
    fill_textured_u16(ref_buf.as<uint16_t>(), w, h, stride, 555);
    fill_textured_u16(src_buf.as<uint16_t>(), w, h, stride, 777);

    FramePlaneViewU16 src_v{src_buf.as<uint16_t>(), w, h, stride};
    FramePlaneViewU16 ref_v{ref_buf.as<uint16_t>(), w, h, stride};

    struct Case { BlockSize bs; int R; };
    const Case cases[] = {{BlockSize::B16x16, 8}, {BlockSize::B32x32, 12}, {BlockSize::B64x64, 24}};

    for (auto c : cases) {
        const uint32_t B      = static_cast<uint32_t>(c.bs);
        const uint32_t bx_cnt = w / B;
        const uint32_t by_cnt = h / B;
        const uint32_t n      = bx_cnt * by_cnt;

        auto blk_buf = gpu.memory_manager().acquire(n * sizeof(SearchBlockDesc));
        auto out_buf = gpu.memory_manager().acquire(n * sizeof(MotionVectorResult));
        auto* blks   = blk_buf.as<SearchBlockDesc>();
        for (uint32_t by = 0; by < by_cnt; ++by) {
            for (uint32_t bx = 0; bx < bx_cnt; ++bx) {
                blks[by * bx_cnt + bx] = SearchBlockDesc{bx * B, by * B, 0, 0, 0};
            }
        }

        std::vector<MotionVectorResult> mv_scalar(n), mv_neon(n);
        me_full_search_scalar_u16(src_v, ref_v, blks, n, c.bs, c.R, c.R, mv_scalar.data());
        me_full_search_neon_u16(src_v, ref_v, blks, n, c.bs, c.R, c.R, mv_neon.data(), 4);
        CHECK(gpu.dispatch_me_u16(src_buf, w, h, stride, ref_buf, stride, blk_buf, n, c.bs, c.R, c.R, out_buf),
              "dispatch_me_u16 failed B=%u R=%d", B, c.R);

        const auto* mv_gpu = out_buf.as<MotionVectorResult>();
        for (uint32_t i = 0; i < n; ++i) {
            CHECK(mv_neon[i].sad == mv_scalar[i].sad &&
                  mv_neon[i].mvx == mv_scalar[i].mvx &&
                  mv_neon[i].mvy == mv_scalar[i].mvy,
                  "ME u16 NEON mismatch B=%u R=%d i=%u", B, c.R, i);
            CHECK(mv_gpu[i].sad == mv_scalar[i].sad &&
                  mv_gpu[i].mvx == mv_scalar[i].mvx &&
                  mv_gpu[i].mvy == mv_scalar[i].mvy,
                  "ME u16 Metal mismatch B=%u R=%d i=%u", B, c.R, i);
        }
    }
    return true;
}

bool test_deterministic_tie_breaking_flat_frame(MetalBackend& gpu) {
    const uint32_t w = 128, h = 128, stride = 128;
    auto src_buf = gpu.memory_manager().acquire(stride * h);
    auto ref_buf = gpu.memory_manager().acquire(stride * h);
    std::memset(src_buf.data(), 128, stride * h);
    std::memset(ref_buf.data(), 128, stride * h);

    auto blk_buf = gpu.memory_manager().acquire(4 * sizeof(SearchBlockDesc));
    auto out_buf = gpu.memory_manager().acquire(4 * sizeof(MotionVectorResult));
    auto* blks   = blk_buf.as<SearchBlockDesc>();
    blks[0] = SearchBlockDesc{0, 0, 0, 0, 0};
    blks[1] = SearchBlockDesc{32, 32, 0, 0, 0};
    blks[2] = SearchBlockDesc{64, 64, 2, -2, 0};
    blks[3] = SearchBlockDesc{96, 96, 0, 0, 0};

    FramePlaneViewU8 src_v{src_buf.as<uint8_t>(), w, h, stride};
    FramePlaneViewU8 ref_v{ref_buf.as<uint8_t>(), w, h, stride};

    std::vector<MotionVectorResult> mv_scalar(4), mv_neon(4);
    me_full_search_scalar_u8(src_v, ref_v, blks, 4, BlockSize::B16x16, 8, 8, mv_scalar.data());
    me_full_search_neon_u8(src_v, ref_v, blks, 4, BlockSize::B16x16, 8, 8, mv_neon.data(), 2);

    // Run GPU 5 times to verify strict determinism
    std::vector<MotionVectorResult> first_gpu(4);
    for (int iter = 0; iter < 5; ++iter) {
        CHECK(gpu.dispatch_me_u8(src_buf, w, h, stride, ref_buf, stride, blk_buf, 4, BlockSize::B16x16, 8, 8, out_buf),
              "flat tie-break dispatch failed");
        const auto* mv_gpu = out_buf.as<MotionVectorResult>();
        for (int i = 0; i < 4; ++i) {
            CHECK(mv_gpu[i].sad == 0 && mv_gpu[i].mvx == mv_scalar[i].mvx && mv_gpu[i].mvy == mv_scalar[i].mvy,
                  "Tie-break mismatch iter=%d i=%d: gpu=(%d,%d) scalar=(%d,%d)",
                  iter, i, mv_gpu[i].mvx, mv_gpu[i].mvy, mv_scalar[i].mvx, mv_scalar[i].mvy);
            CHECK(mv_neon[i].mvx == mv_scalar[i].mvx && mv_neon[i].mvy == mv_scalar[i].mvy,
                  "NEON tie-break mismatch i=%d", i);
            if (iter == 0) first_gpu[i] = mv_gpu[i];
            else {
                CHECK(std::memcmp(&first_gpu[i], &mv_gpu[i], sizeof(MotionVectorResult)) == 0,
                      "Non-deterministic GPU result at iter=%d", iter);
            }
        }
    }
    return true;
}

bool test_sb64_multip_u8(MetalBackend& gpu) {
    const uint32_t w = 256, h = 192, stride = 272;
    auto src_buf = gpu.memory_manager().acquire(stride * h);
    auto ref_buf = gpu.memory_manager().acquire(stride * h);
    fill_textured_u8(ref_buf.as<uint8_t>(), w, h, stride, 31415);

    // Textured src with local shift + noise so different 8x8/16x16/32x32/64x64 partitions choose distinct MVs!
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            int dx = (x < w / 2) ? 5 : -4;
            int dy = (y < h / 2) ? -3 : 6;
            int rx = std::clamp(static_cast<int>(x) + dx, 0, static_cast<int>(w - 1));
            int ry = std::clamp(static_cast<int>(y) + dy, 0, static_cast<int>(h - 1));
            int v  = static_cast<int>(ref_buf.as<uint8_t>()[ry * stride + rx]) + static_cast<int>((x ^ y) & 3);
            src_buf.as<uint8_t>()[y * stride + x] = static_cast<uint8_t>(std::clamp(v, 0, 255));
        }
    }

    const uint32_t sbs_x   = w / 64;
    const uint32_t sbs_y   = h / 64;
    const uint32_t num_sbs = sbs_x * sbs_y;

    auto sb_buf  = gpu.memory_manager().acquire(num_sbs * sizeof(SearchBlockDesc));
    auto out_buf = gpu.memory_manager().acquire(num_sbs * sizeof(Sb64MultiPartitionResult));
    auto* sbs    = sb_buf.as<SearchBlockDesc>();
    for (uint32_t by = 0; by < sbs_y; ++by) {
        for (uint32_t bx = 0; bx < sbs_x; ++bx) {
            sbs[by * sbs_x + bx] = SearchBlockDesc{bx * 64, by * 64, 0, 0, 0};
        }
    }

    FramePlaneViewU8 src_v{src_buf.as<uint8_t>(), w, h, stride};
    FramePlaneViewU8 ref_v{ref_buf.as<uint8_t>(), w, h, stride};

    std::vector<Sb64MultiPartitionResult> res_scalar(num_sbs), res_neon(num_sbs);
    me_sb64_multip_scalar_u8(src_v, ref_v, sbs, num_sbs, 8, 8, res_scalar.data());
    me_sb64_multip_neon_u8(src_v, ref_v, sbs, num_sbs, 8, 8, res_neon.data(), 4);
    CHECK(gpu.dispatch_me_sb64_multip_u8(src_buf, w, h, stride, ref_buf, stride, sb_buf, num_sbs, 8, 8, out_buf),
          "dispatch_me_sb64_multip_u8 failed");

    const auto* res_gpu = out_buf.as<Sb64MultiPartitionResult>();
    for (uint32_t s = 0; s < num_sbs; ++s) {
        for (uint32_t p = 0; p < kSb64PartitionCount; ++p) {
            const auto& sc = res_scalar[s].partitions[p];
            const auto& ne = res_neon[s].partitions[p];
            const auto& gp = res_gpu[s].partitions[p];
            CHECK(ne.sad == sc.sad && ne.mvx == sc.mvx && ne.mvy == sc.mvy,
                  "SB64 multip NEON mismatch sb=%u p=%u: (%d,%d,%u) vs (%d,%d,%u)",
                  s, p, ne.mvx, ne.mvy, ne.sad, sc.mvx, sc.mvy, sc.sad);
            CHECK(gp.sad == sc.sad && gp.mvx == sc.mvx && gp.mvy == sc.mvy,
                  "SB64 multip Metal mismatch sb=%u p=%u: (%d,%d,%u) vs (%d,%d,%u)",
                  s, p, gp.mvx, gp.mvy, gp.sad, sc.mvx, sc.mvy, sc.sad);
        }
    }
    return true;
}

bool test_hme_2level_u8(MetalBackend& gpu) {
    const uint32_t w = 320, h = 256, stride = 352;
    auto src_buf = gpu.memory_manager().acquire(stride * h);
    auto ref_buf = gpu.memory_manager().acquire(stride * h);

    // Generate non-periodic multi-scale textured image (low-frequency structure + fine detail)
    // so 2x2 downsampling preserves distinct spatial features across blocks.
    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> jitter(-8, 8);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            double fx = static_cast<double>(x);
            double fy = static_cast<double>(y);
            double v  = 128.0 +
                        45.0 * std::sin(fx * 0.043 + fy * 0.029) +
                        35.0 * std::cos(fx * 0.019 - fy * 0.053) +
                        25.0 * std::sin((fx * fx + fy * fy) * 0.00017) +
                        jitter(rng);
            ref_buf.as<uint8_t>()[y * stride + x] = static_cast<uint8_t>(std::clamp(static_cast<int>(v), 0, 255));
        }
    }

    // Large synthetic translation (+21, -17) that fine search alone (+/-4) cannot reach without coarse HME!
    const int gt_dx = 21;
    const int gt_dy = -17;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            int rx = std::clamp(static_cast<int>(x) + gt_dx, 0, static_cast<int>(w - 1));
            int ry = std::clamp(static_cast<int>(y) + gt_dy, 0, static_cast<int>(h - 1));
            src_buf.as<uint8_t>()[y * stride + x] = ref_buf.as<uint8_t>()[ry * stride + rx];
        }
    }

    const BlockSize bs = BlockSize::B16x16;
    const uint32_t blocks_x   = w / 16;
    const uint32_t blocks_y   = h / 16;
    const uint32_t num_blocks = blocks_x * blocks_y;
    auto out_buf = gpu.memory_manager().acquire(num_blocks * sizeof(MotionVectorResult));

    FramePlaneViewU8 src_v{src_buf.as<uint8_t>(), w, h, stride};
    FramePlaneViewU8 ref_v{ref_buf.as<uint8_t>(), w, h, stride};

    std::vector<MotionVectorResult> hme_scalar(num_blocks), hme_neon(num_blocks);
    hme_2level_scalar_u8(src_v, ref_v, bs, 16, 16, 4, 4, hme_scalar.data());
    hme_2level_neon_u8(src_v, ref_v, bs, 16, 16, 4, 4, hme_neon.data(), 4);
    CHECK(gpu.dispatch_hme_u8(src_buf, w, h, stride, ref_buf, stride, bs, 16, 16, 4, 4, out_buf),
          "dispatch_hme_u8 failed");

    const auto* hme_gpu = out_buf.as<MotionVectorResult>();
    uint32_t interior_blocks = 0;
    uint32_t exact_gt_hits   = 0;
    for (uint32_t i = 0; i < num_blocks; ++i) {
        CHECK(hme_neon[i].sad == hme_scalar[i].sad &&
              hme_neon[i].mvx == hme_scalar[i].mvx &&
              hme_neon[i].mvy == hme_scalar[i].mvy,
              "HME NEON mismatch i=%u: (%d,%d,%u) vs (%d,%d,%u)",
              i, hme_neon[i].mvx, hme_neon[i].mvy, hme_neon[i].sad,
              hme_scalar[i].mvx, hme_scalar[i].mvy, hme_scalar[i].sad);
        CHECK(hme_gpu[i].sad == hme_scalar[i].sad &&
              hme_gpu[i].mvx == hme_scalar[i].mvx &&
              hme_gpu[i].mvy == hme_scalar[i].mvy,
              "HME Metal mismatch i=%u: (%d,%d,%u) vs (%d,%d,%u)",
              i, hme_gpu[i].mvx, hme_gpu[i].mvy, hme_gpu[i].sad,
              hme_scalar[i].mvx, hme_scalar[i].mvy, hme_scalar[i].sad);

        uint32_t bx = i % blocks_x;
        uint32_t by = i / blocks_x;
        if (bx >= 2 && bx + 3 < blocks_x && by >= 2 && by + 2 < blocks_y) {
            ++interior_blocks;
            if (hme_gpu[i].mvx == gt_dx && hme_gpu[i].mvy == gt_dy && hme_gpu[i].sad == 0) {
                ++exact_gt_hits;
            }
        }
    }
    CHECK(exact_gt_hits * 10 >= interior_blocks * 9,
          "HME failed to recover large shift (+21,-17) on >=90%% of interior blocks: %u/%u hits",
          exact_gt_hits, interior_blocks);
    return true;
}

bool test_memory_pool_and_hybrid_scheduler(MetalBackend& gpu) {
    // 1. Verify persistent buffer pool hits (zero new allocations on reuse)
    gpu.memory_manager().trim_pool();
    auto stats_before = gpu.memory_manager().stats();
    {
        auto b1 = gpu.memory_manager().acquire(65536, StorageMode::Shared);
        CHECK(b1.valid() && b1.data() != nullptr, "acquire failed");
    }
    auto stats_after_first = gpu.memory_manager().stats();
    for (int i = 0; i < 10; ++i) {
        auto b = gpu.memory_manager().acquire(65536, StorageMode::Shared);
        CHECK(b.valid(), "pooled re-acquire failed");
    }
    auto stats_after_reuse = gpu.memory_manager().stats();
    CHECK(stats_after_reuse.allocations == stats_after_first.allocations,
          "Expected zero new allocations during pool reuse (%llu vs %llu)",
          (unsigned long long)stats_after_reuse.allocations,
          (unsigned long long)stats_after_first.allocations);
    CHECK(stats_after_reuse.pool_hits >= stats_before.pool_hits + 10,
          "Expected >= 10 pool hits");

    // 2. Verify WorkloadScheduler Hybrid mode matches Metal & NEON bit-for-bit
    const uint32_t w = 512, h = 256, stride = 512;
    const uint32_t num_blocks = (w / 16) * (h / 16);
    auto src_buf = gpu.memory_manager().acquire(stride * h);
    auto ref_buf = gpu.memory_manager().acquire(stride * h);
    auto blk_buf = gpu.memory_manager().acquire(num_blocks * sizeof(SearchBlockDesc));
    auto out_gpu = gpu.memory_manager().acquire(num_blocks * sizeof(MotionVectorResult));
    auto out_hyb = gpu.memory_manager().acquire(num_blocks * sizeof(MotionVectorResult));

    fill_textured_u8(src_buf.as<uint8_t>(), w, h, stride, 101);
    fill_textured_u8(ref_buf.as<uint8_t>(), w, h, stride, 202);
    auto* blks = blk_buf.as<SearchBlockDesc>();
    for (uint32_t by = 0; by < h / 16; ++by) {
        for (uint32_t bx = 0; bx < w / 16; ++bx) {
            blks[by * (w / 16) + bx] = SearchBlockDesc{bx * 16, by * 16, 0, 0, 0};
        }
    }

    WorkloadScheduler sched(&gpu);
    sched.set_mode(BackendMode::Metal);
    CHECK(sched.execute_me_u8(src_buf, w, h, stride, ref_buf, stride, blk_buf, num_blocks,
                              BlockSize::B16x16, 8, 8, out_gpu), "Scheduler Metal failed");

    sched.set_mode(BackendMode::Hybrid);
    CHECK(sched.execute_me_u8(src_buf, w, h, stride, ref_buf, stride, blk_buf, num_blocks,
                              BlockSize::B16x16, 8, 8, out_hyb), "Scheduler Hybrid failed");

    CHECK(std::memcmp(out_gpu.data(), out_hyb.data(), num_blocks * sizeof(MotionVectorResult)) == 0,
          "Hybrid CPU+GPU scheduler output differs from pure Metal!");

    return true;
}

template <typename Fn>
void run_test(const char* name, Fn&& fn) {
    std::printf("[TEST] %-48s ... ", name);
    std::fflush(stdout);
    if (fn()) {
        std::printf("PASS\n");
        ++g_passed;
    } else {
        std::printf("FAIL\n");
    }
}

}  // namespace

int main() {
    MetalBackend gpu;
    if (!gpu.initialize()) {
        std::fprintf(stderr, "FATAL: MetalBackend initialization failed.\n");
        return 1;
    }

    DeviceInfo info = gpu.device_info();
    std::printf("MetalAV1 Correctness Suite on %s (SIMD=%u, TGMem=%llu KiB, Unified=%s, SVT-AV1=%s)\n",
                info.name.c_str(), info.simd_width,
                static_cast<unsigned long long>(info.threadgroup_memory_bytes / 1024),
                info.has_unified_memory ? "yes" : "no",
                has_svt_av1_baseline() ? "linked" : "no");

    run_test("batch_sad_and_ssd_u8 (all sizes, odd stride)", [&]() { return test_batch_sad_and_ssd_u8(gpu); });
    run_test("batch_sad_and_ssd_u16 (10-bit + 64-bit SSD)",  [&]() { return test_batch_sad_and_ssd_u16_and_overflow(gpu); });
    run_test("me_full_search_u8 (GT shift, edges, SVT-AV1)", [&]() { return test_me_full_search_exact_and_edges(gpu); });
    run_test("me_full_search_u16 (tiled + device fallback)", [&]() { return test_me_full_search_u16_and_fallback(gpu); });
    run_test("deterministic_tie_breaking_flat_frame",        [&]() { return test_deterministic_tie_breaking_flat_frame(gpu); });
    run_test("me_sb64_multip_u8 (all 85 SVT partitions)",    [&]() { return test_sb64_multip_u8(gpu); });
    run_test("hme_2level_u8 (downsample + coarse + fine)",   [&]() { return test_hme_2level_u8(gpu); });
    run_test("memory_pool_reuse_and_hybrid_scheduler",       [&]() { return test_memory_pool_and_hybrid_scheduler(gpu); });

    std::printf("\nSummary: %d passed, %d failed\n", g_passed, g_failures);
    return g_failures == 0 ? 0 : 1;
}
