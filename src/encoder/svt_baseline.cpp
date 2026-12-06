#include "metalav1/cpu_kernels.h"

#include <algorithm>
#include <limits>
#include <thread>
#include <vector>

#if defined(METALAV1_HAS_SVT_AV1) && METALAV1_HAS_SVT_AV1
extern "C" {
void svt_sad_loop_kernel_neon_dotprod(uint8_t* src, uint32_t src_stride,
                                      uint8_t* ref, uint32_t ref_stride,
                                      uint32_t block_height, uint32_t block_width,
                                      uint64_t* best_sad, int16_t* x_search_center,
                                      int16_t* y_search_center, uint32_t src_stride_raw,
                                      uint8_t skip_search_line, int16_t search_area_width,
                                      int16_t search_area_height);
}
#endif

namespace metalav1 {

bool has_svt_av1_baseline() noexcept {
#if defined(METALAV1_HAS_SVT_AV1) && METALAV1_HAS_SVT_AV1
    return true;
#else
    return false;
#endif
}

void me_full_search_svt_neon_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                                const SearchBlockDesc* blocks, uint32_t num_blocks,
                                BlockSize block_size, int32_t search_rx, int32_t search_ry,
                                MotionVectorResult* out_mvs, uint32_t num_threads) {
#if defined(METALAV1_HAS_SVT_AV1) && METALAV1_HAS_SVT_AV1
    const uint32_t B     = static_cast<uint32_t>(block_size);
    const int32_t  max_x = static_cast<int32_t>(src.width) - static_cast<int32_t>(B);
    const int32_t  max_y = static_cast<int32_t>(src.height) - static_cast<int32_t>(B);

    auto run_range = [&](uint32_t start, uint32_t end) {
        for (uint32_t i = start; i < end; ++i) {
            const auto& blk = blocks[i];
            auto clamp_i32  = [](int32_t v, int32_t lo, int32_t hi) { return v < lo ? lo : (v > hi ? hi : v); };
            const int32_t ref_x0 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x - search_rx, 0, max_x);
            const int32_t ref_y0 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y - search_ry, 0, max_y);
            const int32_t ref_x1 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x + search_rx, 0, max_x);
            const int32_t ref_y1 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y + search_ry, 0, max_y);

            const int16_t sa_w = static_cast<int16_t>(ref_x1 - ref_x0 + 1);
            const int16_t sa_h = static_cast<int16_t>(ref_y1 - ref_y0 + 1);

            uint64_t best_sad = std::numeric_limits<uint64_t>::max();
            int16_t  best_cx  = 0;
            int16_t  best_cy  = 0;

            svt_sad_loop_kernel_neon_dotprod(
                const_cast<uint8_t*>(src.data + blk.src_y * src.stride + blk.src_x),
                src.stride,
                const_cast<uint8_t*>(ref.data + static_cast<uint32_t>(ref_y0) * ref.stride + static_cast<uint32_t>(ref_x0)),
                ref.stride,
                B, B,
                &best_sad, &best_cx, &best_cy,
                ref.stride, 0, sa_w, sa_h);

            int16_t mvx = static_cast<int16_t>((ref_x0 + best_cx) - static_cast<int32_t>(blk.src_x));
            int16_t mvy = static_cast<int16_t>((ref_y0 + best_cy) - static_cast<int32_t>(blk.src_y));
            out_mvs[i]  = MotionVectorResult{mvx, mvy, static_cast<uint32_t>(best_sad)};
        }
    };

    const uint32_t nt = std::min(std::max(1u, num_threads), num_blocks);
    if (nt <= 1) {
        run_range(0, num_blocks);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(nt - 1);
    const uint32_t base = num_blocks / nt;
    const uint32_t rem  = num_blocks % nt;
    for (uint32_t t = 1; t < nt; ++t) {
        uint32_t s = t * base + std::min(t, rem);
        uint32_t e = s + base + (t < rem ? 1u : 0u);
        workers.emplace_back(run_range, s, e);
    }
    run_range(0, base + (0 < rem ? 1u : 0u));
    for (auto& w : workers) w.join();
#else
    me_full_search_neon_u8(src, ref, blocks, num_blocks, block_size, search_rx, search_ry, out_mvs, num_threads);
#endif
}

}  // namespace metalav1
