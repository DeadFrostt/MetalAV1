#include "metalav1/cpu_kernels.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define METALAV1_ARM_NEON 1
#else
#define METALAV1_ARM_NEON 0
#endif

namespace metalav1 {

namespace {

// Lightweight persistent thread pool so multi-threaded CPU baselines pay zero thread-spawn overhead.
class StaticThreadPool {
public:
    explicit StaticThreadPool(uint32_t max_threads) {
        uint32_t n = std::max(1u, max_threads);
        workers_.reserve(n - 1);
        for (uint32_t i = 1; i < n; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~StaticThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void parallel_for(uint32_t count, uint32_t requested_threads, const std::function<void(uint32_t, uint32_t)>& fn) {
        uint32_t n_threads = std::min({requested_threads, static_cast<uint32_t>(workers_.size() + 1), count});
        if (n_threads <= 1) {
            fn(0, count);
            return;
        }

        std::lock_guard<std::mutex> run_lock(run_mtx_);
        {
            std::lock_guard<std::mutex> lock(mtx_);
            current_fn_     = &fn;
            current_count_  = count;
            active_threads_ = n_threads;
            remaining_.store(n_threads - 1, std::memory_order_release);
            ++gen_;
        }
        cv_start_.notify_all();

        // Main thread runs slice 0
        run_slice(0, n_threads, count, fn);

        // Wait for worker slices
        std::unique_lock<std::mutex> lock(mtx_);
        cv_done_.wait(lock, [this]() { return remaining_.load(std::memory_order_acquire) == 0; });
        current_fn_ = nullptr;
    }

private:
    static void run_slice(uint32_t tid, uint32_t n_threads, uint32_t count,
                          const std::function<void(uint32_t, uint32_t)>& fn) {
        uint32_t base  = count / n_threads;
        uint32_t rem   = count % n_threads;
        uint32_t start = tid * base + std::min(tid, rem);
        uint32_t end   = start + base + (tid < rem ? 1u : 0u);
        if (start < end) {
            fn(start, end);
        }
    }

    void worker_loop(uint32_t tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            const std::function<void(uint32_t, uint32_t)>* fn = nullptr;
            uint32_t count = 0;
            uint32_t active = 0;
            {
                std::unique_lock<std::mutex> lock(mtx_);
                cv_start_.wait(lock, [&]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
                fn       = current_fn_;
                count    = current_count_;
                active   = active_threads_;
            }

            if (fn && tid < active) {
                run_slice(tid, active, count, *fn);
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lock(mtx_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::vector<std::thread>                      workers_;
    std::mutex                                    run_mtx_;
    std::mutex                                    mtx_;
    std::condition_variable                       cv_start_;
    std::condition_variable                       cv_done_;
    const std::function<void(uint32_t, uint32_t)>* current_fn_     = nullptr;
    uint32_t                                      current_count_  = 0;
    uint32_t                                      active_threads_ = 1;
    uint64_t                                      gen_            = 0;
    std::atomic<uint32_t>                         remaining_{0};
    bool                                          stop_           = false;
};

StaticThreadPool& get_pool() {
    static StaticThreadPool pool(std::max(1u, std::thread::hardware_concurrency()));
    return pool;
}

inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

}  // namespace

// ============================================================================
// Scalar Reference Implementations
// ============================================================================

uint32_t sad_block_scalar_u8(const uint8_t* src, uint32_t src_stride,
                             const uint8_t* ref, uint32_t ref_stride,
                             uint32_t block_size) {
    uint32_t acc = 0;
    for (uint32_t r = 0; r < block_size; ++r) {
        const uint8_t* s = src + r * src_stride;
        const uint8_t* p = ref + r * ref_stride;
        for (uint32_t c = 0; c < block_size; ++c) {
            acc += static_cast<uint32_t>(std::abs(static_cast<int32_t>(s[c]) - static_cast<int32_t>(p[c])));
        }
    }
    return acc;
}

uint32_t sad_block_scalar_u16(const uint16_t* src, uint32_t src_stride,
                              const uint16_t* ref, uint32_t ref_stride,
                              uint32_t block_size) {
    uint32_t acc = 0;
    for (uint32_t r = 0; r < block_size; ++r) {
        const uint16_t* s = src + r * src_stride;
        const uint16_t* p = ref + r * ref_stride;
        for (uint32_t c = 0; c < block_size; ++c) {
            acc += static_cast<uint32_t>(std::abs(static_cast<int32_t>(s[c]) - static_cast<int32_t>(p[c])));
        }
    }
    return acc;
}

uint64_t ssd_block_scalar_u8(const uint8_t* src, uint32_t src_stride,
                             const uint8_t* ref, uint32_t ref_stride,
                             uint32_t block_size) {
    uint64_t acc = 0;
    for (uint32_t r = 0; r < block_size; ++r) {
        const uint8_t* s = src + r * src_stride;
        const uint8_t* p = ref + r * ref_stride;
        for (uint32_t c = 0; c < block_size; ++c) {
            int64_t d = static_cast<int64_t>(s[c]) - static_cast<int64_t>(p[c]);
            acc += static_cast<uint64_t>(d * d);
        }
    }
    return acc;
}

uint64_t ssd_block_scalar_u16(const uint16_t* src, uint32_t src_stride,
                              const uint16_t* ref, uint32_t ref_stride,
                              uint32_t block_size) {
    uint64_t acc = 0;
    for (uint32_t r = 0; r < block_size; ++r) {
        const uint16_t* s = src + r * src_stride;
        const uint16_t* p = ref + r * ref_stride;
        for (uint32_t c = 0; c < block_size; ++c) {
            int64_t d = static_cast<int64_t>(s[c]) - static_cast<int64_t>(p[c]);
            acc += static_cast<uint64_t>(d * d);
        }
    }
    return acc;
}

void batch_sad_scalar_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                         const BlockPairDesc* pairs, uint32_t num_pairs,
                         BlockSize block_size, uint32_t* out_sad) {
    const uint32_t B = static_cast<uint32_t>(block_size);
    for (uint32_t i = 0; i < num_pairs; ++i) {
        const auto& p = pairs[i];
        out_sad[i] = sad_block_scalar_u8(src.data + p.src_y * src.stride + p.src_x, src.stride,
                                         ref.data + p.ref_y * ref.stride + p.ref_x, ref.stride, B);
    }
}

void batch_sad_scalar_u16(const FramePlaneViewU16& src, const FramePlaneViewU16& ref,
                          const BlockPairDesc* pairs, uint32_t num_pairs,
                          BlockSize block_size, uint32_t* out_sad) {
    const uint32_t B = static_cast<uint32_t>(block_size);
    for (uint32_t i = 0; i < num_pairs; ++i) {
        const auto& p = pairs[i];
        out_sad[i] = sad_block_scalar_u16(src.data + p.src_y * src.stride + p.src_x, src.stride,
                                          ref.data + p.ref_y * ref.stride + p.ref_x, ref.stride, B);
    }
}

void batch_ssd_scalar_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                         const BlockPairDesc* pairs, uint32_t num_pairs,
                         BlockSize block_size, uint64_t* out_ssd) {
    const uint32_t B = static_cast<uint32_t>(block_size);
    for (uint32_t i = 0; i < num_pairs; ++i) {
        const auto& p = pairs[i];
        out_ssd[i] = ssd_block_scalar_u8(src.data + p.src_y * src.stride + p.src_x, src.stride,
                                         ref.data + p.ref_y * ref.stride + p.ref_x, ref.stride, B);
    }
}

void batch_ssd_scalar_u16(const FramePlaneViewU16& src, const FramePlaneViewU16& ref,
                          const BlockPairDesc* pairs, uint32_t num_pairs,
                          BlockSize block_size, uint64_t* out_ssd) {
    const uint32_t B = static_cast<uint32_t>(block_size);
    for (uint32_t i = 0; i < num_pairs; ++i) {
        const auto& p = pairs[i];
        out_ssd[i] = ssd_block_scalar_u16(src.data + p.src_y * src.stride + p.src_x, src.stride,
                                          ref.data + p.ref_y * ref.stride + p.ref_x, ref.stride, B);
    }
}

void me_full_search_scalar_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                              const SearchBlockDesc* blocks, uint32_t num_blocks,
                              BlockSize block_size, int32_t search_rx, int32_t search_ry,
                              MotionVectorResult* out_mvs) {
    const uint32_t B     = static_cast<uint32_t>(block_size);
    const int32_t  max_x = static_cast<int32_t>(src.width) - static_cast<int32_t>(B);
    const int32_t  max_y = static_cast<int32_t>(src.height) - static_cast<int32_t>(B);

    for (uint32_t i = 0; i < num_blocks; ++i) {
        const auto& blk = blocks[i];
        const int32_t ref_x0 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x - search_rx, 0, max_x);
        const int32_t ref_y0 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y - search_ry, 0, max_y);
        const int32_t ref_x1 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x + search_rx, 0, max_x);
        const int32_t ref_y1 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y + search_ry, 0, max_y);

        const uint8_t* src_ptr = src.data + blk.src_y * src.stride + blk.src_x;
        uint32_t best_sad      = std::numeric_limits<uint32_t>::max();
        int16_t  best_mvx      = 0;
        int16_t  best_mvy      = 0;

        for (int32_t ry = ref_y0; ry <= ref_y1; ++ry) {
            for (int32_t rx = ref_x0; rx <= ref_x1; ++rx) {
                uint32_t sad = sad_block_scalar_u8(src_ptr, src.stride,
                                                   ref.data + static_cast<uint32_t>(ry) * ref.stride + static_cast<uint32_t>(rx),
                                                   ref.stride, B);
                // Strictly '<' in row-major (ry, rx) order matches GPU deterministic tie-breaking!
                if (sad < best_sad) {
                    best_sad = sad;
                    best_mvx = static_cast<int16_t>(rx - static_cast<int32_t>(blk.src_x));
                    best_mvy = static_cast<int16_t>(ry - static_cast<int32_t>(blk.src_y));
                }
            }
        }
        out_mvs[i] = MotionVectorResult{best_mvx, best_mvy, best_sad};
    }
}

void me_full_search_scalar_u16(const FramePlaneViewU16& src, const FramePlaneViewU16& ref,
                               const SearchBlockDesc* blocks, uint32_t num_blocks,
                               BlockSize block_size, int32_t search_rx, int32_t search_ry,
                               MotionVectorResult* out_mvs) {
    const uint32_t B     = static_cast<uint32_t>(block_size);
    const int32_t  max_x = static_cast<int32_t>(src.width) - static_cast<int32_t>(B);
    const int32_t  max_y = static_cast<int32_t>(src.height) - static_cast<int32_t>(B);

    for (uint32_t i = 0; i < num_blocks; ++i) {
        const auto& blk = blocks[i];
        const int32_t ref_x0 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x - search_rx, 0, max_x);
        const int32_t ref_y0 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y - search_ry, 0, max_y);
        const int32_t ref_x1 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x + search_rx, 0, max_x);
        const int32_t ref_y1 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y + search_ry, 0, max_y);

        const uint16_t* src_ptr = src.data + blk.src_y * src.stride + blk.src_x;
        uint32_t best_sad       = std::numeric_limits<uint32_t>::max();
        int16_t  best_mvx       = 0;
        int16_t  best_mvy       = 0;

        for (int32_t ry = ref_y0; ry <= ref_y1; ++ry) {
            for (int32_t rx = ref_x0; rx <= ref_x1; ++rx) {
                uint32_t sad = sad_block_scalar_u16(src_ptr, src.stride,
                                                    ref.data + static_cast<uint32_t>(ry) * ref.stride + static_cast<uint32_t>(rx),
                                                    ref.stride, B);
                if (sad < best_sad) {
                    best_sad = sad;
                    best_mvx = static_cast<int16_t>(rx - static_cast<int32_t>(blk.src_x));
                    best_mvy = static_cast<int16_t>(ry - static_cast<int32_t>(blk.src_y));
                }
            }
        }
        out_mvs[i] = MotionVectorResult{best_mvx, best_mvy, best_sad};
    }
}

void me_sb64_multip_scalar_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                              const SearchBlockDesc* sb_blocks, uint32_t num_sbs,
                              int32_t search_rx, int32_t search_ry,
                              Sb64MultiPartitionResult* out_results) {
    const int32_t max_x = static_cast<int32_t>(src.width) - 64;
    const int32_t max_y = static_cast<int32_t>(src.height) - 64;

    for (uint32_t sbi = 0; sbi < num_sbs; ++sbi) {
        const auto& blk = sb_blocks[sbi];
        auto& res       = out_results[sbi];
        for (uint32_t p = 0; p < kSb64PartitionCount; ++p) {
            res.partitions[p] = MotionVectorResult{0, 0, std::numeric_limits<uint32_t>::max()};
        }

        const int32_t ref_x0 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x - search_rx, 0, max_x);
        const int32_t ref_y0 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y - search_ry, 0, max_y);
        const int32_t ref_x1 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x + search_rx, 0, max_x);
        const int32_t ref_y1 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y + search_ry, 0, max_y);

        for (int32_t ry = ref_y0; ry <= ref_y1; ++ry) {
            for (int32_t rx = ref_x0; rx <= ref_x1; ++rx) {
                const int16_t mvx = static_cast<int16_t>(rx - static_cast<int32_t>(blk.src_x));
                const int16_t mvy = static_cast<int16_t>(ry - static_cast<int32_t>(blk.src_y));

                uint32_t sad8[64];
                for (uint32_t by = 0; by < 8; ++by) {
                    for (uint32_t bx = 0; bx < 8; ++bx) {
                        uint32_t idx = by * 8 + bx;
                        uint32_t s   = sad_block_scalar_u8(
                            src.data + (blk.src_y + by * 8) * src.stride + (blk.src_x + bx * 8), src.stride,
                            ref.data + (static_cast<uint32_t>(ry) + by * 8) * ref.stride + (static_cast<uint32_t>(rx) + bx * 8),
                            ref.stride, 8);
                        sad8[idx] = s;
                        if (s < res.partitions[kSb64Offset8x8 + idx].sad) {
                            res.partitions[kSb64Offset8x8 + idx] = MotionVectorResult{mvx, mvy, s};
                        }
                    }
                }

                uint32_t sad16[16];
                for (uint32_t by = 0; by < 4; ++by) {
                    for (uint32_t bx = 0; bx < 4; ++bx) {
                        uint32_t idx = by * 4 + bx;
                        uint32_t s   = sad8[(by * 2) * 8 + bx * 2] +
                                       sad8[(by * 2) * 8 + bx * 2 + 1] +
                                       sad8[(by * 2 + 1) * 8 + bx * 2] +
                                       sad8[(by * 2 + 1) * 8 + bx * 2 + 1];
                        sad16[idx] = s;
                        if (s < res.partitions[kSb64Offset16x16 + idx].sad) {
                            res.partitions[kSb64Offset16x16 + idx] = MotionVectorResult{mvx, mvy, s};
                        }
                    }
                }

                uint32_t sad32[4];
                for (uint32_t by = 0; by < 2; ++by) {
                    for (uint32_t bx = 0; bx < 2; ++bx) {
                        uint32_t idx = by * 2 + bx;
                        uint32_t s   = sad16[(by * 2) * 4 + bx * 2] +
                                       sad16[(by * 2) * 4 + bx * 2 + 1] +
                                       sad16[(by * 2 + 1) * 4 + bx * 2] +
                                       sad16[(by * 2 + 1) * 4 + bx * 2 + 1];
                        sad32[idx] = s;
                        if (s < res.partitions[kSb64Offset32x32 + idx].sad) {
                            res.partitions[kSb64Offset32x32 + idx] = MotionVectorResult{mvx, mvy, s};
                        }
                    }
                }

                uint32_t sad64 = sad32[0] + sad32[1] + sad32[2] + sad32[3];
                if (sad64 < res.partitions[kSb64Offset64x64].sad) {
                    res.partitions[kSb64Offset64x64] = MotionVectorResult{mvx, mvy, sad64};
                }
            }
        }
    }
}

void hme_2level_scalar_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                          BlockSize block_size, int32_t coarse_rx, int32_t coarse_ry,
                          int32_t fine_rx, int32_t fine_ry,
                          MotionVectorResult* out_mvs) {
    const uint32_t B        = static_cast<uint32_t>(block_size);
    const uint32_t blocks_x = src.width / B;
    const uint32_t blocks_y = src.height / B;
    const uint32_t half_w   = src.width / 2;
    const uint32_t half_h   = src.height / 2;
    const uint32_t half_B   = B / 2;

    std::vector<uint8_t> src_half(static_cast<size_t>(half_w) * half_h);
    std::vector<uint8_t> ref_half(static_cast<size_t>(half_w) * half_h);

    auto downsample = [](const FramePlaneViewU8& in, uint8_t* out, uint32_t dw, uint32_t dh) {
        for (uint32_t y = 0; y < dh; ++y) {
            uint32_t sy0 = std::min(y * 2, in.height - 1);
            uint32_t sy1 = std::min(y * 2 + 1, in.height - 1);
            for (uint32_t x = 0; x < dw; ++x) {
                uint32_t sx0 = std::min(x * 2, in.width - 1);
                uint32_t sx1 = std::min(x * 2 + 1, in.width - 1);
                uint32_t sum = static_cast<uint32_t>(in.data[sy0 * in.stride + sx0]) +
                               static_cast<uint32_t>(in.data[sy0 * in.stride + sx1]) +
                               static_cast<uint32_t>(in.data[sy1 * in.stride + sx0]) +
                               static_cast<uint32_t>(in.data[sy1 * in.stride + sx1]) + 2u;
                out[y * dw + x] = static_cast<uint8_t>(sum >> 2);
            }
        }
    };

    downsample(src, src_half.data(), half_w, half_h);
    downsample(ref, ref_half.data(), half_w, half_h);

    const uint32_t num_blocks = blocks_x * blocks_y;
    std::vector<SearchBlockDesc> coarse_blocks(num_blocks);
    std::vector<MotionVectorResult> coarse_mvs(num_blocks);
    for (uint32_t by = 0; by < blocks_y; ++by) {
        for (uint32_t bx = 0; bx < blocks_x; ++bx) {
            coarse_blocks[by * blocks_x + bx] = SearchBlockDesc{bx * half_B, by * half_B, 0, 0, 0};
        }
    }

    FramePlaneViewU8 src_hv{src_half.data(), half_w, half_h, half_w};
    FramePlaneViewU8 ref_hv{ref_half.data(), half_w, half_h, half_w};
    me_full_search_scalar_u8(src_hv, ref_hv, coarse_blocks.data(), num_blocks,
                             static_cast<BlockSize>(half_B), coarse_rx, coarse_ry, coarse_mvs.data());

    const int32_t max_x = static_cast<int32_t>(src.width) - static_cast<int32_t>(B);
    const int32_t max_y = static_cast<int32_t>(src.height) - static_cast<int32_t>(B);

    for (uint32_t by = 0; by < blocks_y; ++by) {
        for (uint32_t bx = 0; bx < blocks_x; ++bx) {
            const uint32_t idx   = by * blocks_x + bx;
            const uint32_t src_x = bx * B;
            const uint32_t src_y = by * B;
            const int32_t  cx    = static_cast<int32_t>(coarse_mvs[idx].mvx) * 2;
            const int32_t  cy    = static_cast<int32_t>(coarse_mvs[idx].mvy) * 2;

            const int32_t ref_x0 = clamp_i32(static_cast<int32_t>(src_x) + cx - fine_rx, 0, max_x);
            const int32_t ref_y0 = clamp_i32(static_cast<int32_t>(src_y) + cy - fine_ry, 0, max_y);
            const int32_t ref_x1 = clamp_i32(static_cast<int32_t>(src_x) + cx + fine_rx, 0, max_x);
            const int32_t ref_y1 = clamp_i32(static_cast<int32_t>(src_y) + cy + fine_ry, 0, max_y);

            const uint8_t* s_ptr = src.data + src_y * src.stride + src_x;
            uint32_t best_sad    = std::numeric_limits<uint32_t>::max();
            int16_t  best_mvx    = 0;
            int16_t  best_mvy    = 0;

            for (int32_t ry = ref_y0; ry <= ref_y1; ++ry) {
                for (int32_t rx = ref_x0; rx <= ref_x1; ++rx) {
                    uint32_t sad = sad_block_scalar_u8(
                        s_ptr, src.stride,
                        ref.data + static_cast<uint32_t>(ry) * ref.stride + static_cast<uint32_t>(rx),
                        ref.stride, B);
                    if (sad < best_sad) {
                        best_sad = sad;
                        best_mvx = static_cast<int16_t>(rx - static_cast<int32_t>(src_x));
                        best_mvy = static_cast<int16_t>(ry - static_cast<int32_t>(src_y));
                    }
                }
            }

            // Explicit (0,0) check with strictly '<' (index num_cands loses ties to fine window)
            const bool zero_in_window = (static_cast<int32_t>(src_x) >= ref_x0 && static_cast<int32_t>(src_x) <= ref_x1 &&
                                         static_cast<int32_t>(src_y) >= ref_y0 && static_cast<int32_t>(src_y) <= ref_y1);
            if (!zero_in_window) {
                uint32_t zsad = sad_block_scalar_u8(s_ptr, src.stride,
                                                    ref.data + src_y * ref.stride + src_x, ref.stride, B);
                if (zsad < best_sad) {
                    best_sad = zsad;
                    best_mvx = 0;
                    best_mvy = 0;
                }
            }

            out_mvs[idx] = MotionVectorResult{best_mvx, best_mvy, best_sad};
        }
    }
}

// ============================================================================
// Optimized ARM NEON + DotProd Implementations
// ============================================================================

#if METALAV1_ARM_NEON

namespace {

inline uint32_t sad_8x8_neon_u8(const uint8_t* src, uint32_t src_stride,
                                const uint8_t* ref, uint32_t ref_stride) {
    uint16x8_t acc = vdupq_n_u16(0);
    for (uint32_t r = 0; r < 8; ++r) {
        acc = vabal_u8(acc, vld1_u8(src), vld1_u8(ref));
        src += src_stride;
        ref += ref_stride;
    }
    return vaddlvq_u16(acc);
}

inline uint32_t sad_16x16_neon_u8(const uint8_t* src, uint32_t src_stride,
                                  const uint8_t* ref, uint32_t ref_stride) {
#if defined(__ARM_FEATURE_DOTPROD)
    uint32x4_t acc  = vdupq_n_u32(0);
    uint8x16_t ones = vdupq_n_u8(1);
    for (uint32_t r = 0; r < 16; ++r) {
        uint8x16_t diff = vabdq_u8(vld1q_u8(src), vld1q_u8(ref));
        acc             = vdotq_u32(acc, diff, ones);
        src += src_stride;
        ref += ref_stride;
    }
    return vaddvq_u32(acc);
#else
    uint16x8_t acc = vdupq_n_u16(0);
    for (uint32_t r = 0; r < 16; ++r) {
        uint8x16_t diff = vabdq_u8(vld1q_u8(src), vld1q_u8(ref));
        acc             = vpadalq_u8(acc, diff);
        src += src_stride;
        ref += ref_stride;
    }
    return vaddlvq_u16(acc);
#endif
}

inline uint32_t sad_32x32_neon_u8(const uint8_t* src, uint32_t src_stride,
                                  const uint8_t* ref, uint32_t ref_stride) {
#if defined(__ARM_FEATURE_DOTPROD)
    uint32x4_t acc0 = vdupq_n_u32(0);
    uint32x4_t acc1 = vdupq_n_u32(0);
    uint8x16_t ones = vdupq_n_u8(1);
    for (uint32_t r = 0; r < 32; ++r) {
        acc0 = vdotq_u32(acc0, vabdq_u8(vld1q_u8(src + 0), vld1q_u8(ref + 0)), ones);
        acc1 = vdotq_u32(acc1, vabdq_u8(vld1q_u8(src + 16), vld1q_u8(ref + 16)), ones);
        src += src_stride;
        ref += ref_stride;
    }
    return vaddvq_u32(vaddq_u32(acc0, acc1));
#else
    uint16x8_t acc0 = vdupq_n_u16(0);
    uint16x8_t acc1 = vdupq_n_u16(0);
    for (uint32_t r = 0; r < 32; ++r) {
        acc0 = vpadalq_u8(acc0, vabdq_u8(vld1q_u8(src + 0), vld1q_u8(ref + 0)));
        acc1 = vpadalq_u8(acc1, vabdq_u8(vld1q_u8(src + 16), vld1q_u8(ref + 16)));
        src += src_stride;
        ref += ref_stride;
    }
    return vaddlvq_u16(acc0) + vaddlvq_u16(acc1);
#endif
}

inline uint32_t sad_64x64_neon_u8(const uint8_t* src, uint32_t src_stride,
                                  const uint8_t* ref, uint32_t ref_stride) {
#if defined(__ARM_FEATURE_DOTPROD)
    uint32x4_t acc0 = vdupq_n_u32(0);
    uint32x4_t acc1 = vdupq_n_u32(0);
    uint32x4_t acc2 = vdupq_n_u32(0);
    uint32x4_t acc3 = vdupq_n_u32(0);
    uint8x16_t ones = vdupq_n_u8(1);
    for (uint32_t r = 0; r < 64; ++r) {
        acc0 = vdotq_u32(acc0, vabdq_u8(vld1q_u8(src + 0), vld1q_u8(ref + 0)), ones);
        acc1 = vdotq_u32(acc1, vabdq_u8(vld1q_u8(src + 16), vld1q_u8(ref + 16)), ones);
        acc2 = vdotq_u32(acc2, vabdq_u8(vld1q_u8(src + 32), vld1q_u8(ref + 32)), ones);
        acc3 = vdotq_u32(acc3, vabdq_u8(vld1q_u8(src + 48), vld1q_u8(ref + 48)), ones);
        src += src_stride;
        ref += ref_stride;
    }
    return vaddvq_u32(vaddq_u32(vaddq_u32(acc0, acc1), vaddq_u32(acc2, acc3)));
#else
    uint32x4_t sum = vdupq_n_u32(0);
    for (uint32_t r = 0; r < 64; ++r) {
        uint16x8_t row = vdupq_n_u16(0);
        row = vpadalq_u8(row, vabdq_u8(vld1q_u8(src + 0), vld1q_u8(ref + 0)));
        row = vpadalq_u8(row, vabdq_u8(vld1q_u8(src + 16), vld1q_u8(ref + 16)));
        row = vpadalq_u8(row, vabdq_u8(vld1q_u8(src + 32), vld1q_u8(ref + 32)));
        row = vpadalq_u8(row, vabdq_u8(vld1q_u8(src + 48), vld1q_u8(ref + 48)));
        sum = vpadalq_u16(sum, row);
        src += src_stride;
        ref += ref_stride;
    }
    return vaddvq_u32(sum);
#endif
}

// 4-way horizontal NEON DotProd SAD (computes ref+0, +1, +2, +3 simultaneously, reusing src loads).
inline uint32x4_t sad_block_4d_neon_u8(const uint8_t* src, uint32_t src_stride,
                                       const uint8_t* ref, uint32_t ref_stride,
                                       uint32_t B) {
    if (B == 8) {
        uint16x8_t a0 = vdupq_n_u16(0), a1 = vdupq_n_u16(0), a2 = vdupq_n_u16(0), a3 = vdupq_n_u16(0);
        for (uint32_t r = 0; r < 8; ++r) {
            uint8x8_t s = vld1_u8(src);
            a0 = vabal_u8(a0, s, vld1_u8(ref + 0));
            a1 = vabal_u8(a1, s, vld1_u8(ref + 1));
            a2 = vabal_u8(a2, s, vld1_u8(ref + 2));
            a3 = vabal_u8(a3, s, vld1_u8(ref + 3));
            src += src_stride;
            ref += ref_stride;
        }
        uint32_t out[4] = {vaddlvq_u16(a0), vaddlvq_u16(a1), vaddlvq_u16(a2), vaddlvq_u16(a3)};
        return vld1q_u32(out);
    }

#if defined(__ARM_FEATURE_DOTPROD)
    uint32x4_t acc0 = vdupq_n_u32(0);
    uint32x4_t acc1 = vdupq_n_u32(0);
    uint32x4_t acc2 = vdupq_n_u32(0);
    uint32x4_t acc3 = vdupq_n_u32(0);
    uint8x16_t ones = vdupq_n_u8(1);

    for (uint32_t r = 0; r < B; ++r) {
        for (uint32_t c = 0; c < B; c += 16) {
            uint8x16_t s = vld1q_u8(src + c);
            acc0 = vdotq_u32(acc0, vabdq_u8(s, vld1q_u8(ref + c + 0)), ones);
            acc1 = vdotq_u32(acc1, vabdq_u8(s, vld1q_u8(ref + c + 1)), ones);
            acc2 = vdotq_u32(acc2, vabdq_u8(s, vld1q_u8(ref + c + 2)), ones);
            acc3 = vdotq_u32(acc3, vabdq_u8(s, vld1q_u8(ref + c + 3)), ones);
        }
        src += src_stride;
        ref += ref_stride;
    }

    uint32x4_t t01 = vpaddq_u32(acc0, acc1);
    uint32x4_t t23 = vpaddq_u32(acc2, acc3);
    return vpaddq_u32(t01, t23);
#else
    uint32_t out[4] = {
        sad_block_neon_u8(src, src_stride, ref + 0, ref_stride, B),
        sad_block_neon_u8(src, src_stride, ref + 1, ref_stride, B),
        sad_block_neon_u8(src, src_stride, ref + 2, ref_stride, B),
        sad_block_neon_u8(src, src_stride, ref + 3, ref_stride, B),
    };
    return vld1q_u32(out);
#endif
}

// 4-way horizontal NEON 10-bit (uint16_t) SAD
inline uint32x4_t sad_block_4d_neon_u16(const uint16_t* src, uint32_t src_stride,
                                        const uint16_t* ref, uint32_t ref_stride,
                                        uint32_t B) {
    uint32x4_t acc0 = vdupq_n_u32(0);
    uint32x4_t acc1 = vdupq_n_u32(0);
    uint32x4_t acc2 = vdupq_n_u32(0);
    uint32x4_t acc3 = vdupq_n_u32(0);

    for (uint32_t r = 0; r < B; ++r) {
        for (uint32_t c = 0; c < B; c += 8) {
            uint16x8_t s = vld1q_u16(src + c);
            acc0 = vpadalq_u16(acc0, vabdq_u16(s, vld1q_u16(ref + c + 0)));
            acc1 = vpadalq_u16(acc1, vabdq_u16(s, vld1q_u16(ref + c + 1)));
            acc2 = vpadalq_u16(acc2, vabdq_u16(s, vld1q_u16(ref + c + 2)));
            acc3 = vpadalq_u16(acc3, vabdq_u16(s, vld1q_u16(ref + c + 3)));
        }
        src += src_stride;
        ref += ref_stride;
    }

    uint32x4_t t01 = vpaddq_u32(acc0, acc1);
    uint32x4_t t23 = vpaddq_u32(acc2, acc3);
    return vpaddq_u32(t01, t23);
}

}  // namespace

uint32_t sad_block_neon_u8(const uint8_t* src, uint32_t src_stride,
                           const uint8_t* ref, uint32_t ref_stride,
                           uint32_t block_size) {
    switch (block_size) {
        case 8:  return sad_8x8_neon_u8(src, src_stride, ref, ref_stride);
        case 16: return sad_16x16_neon_u8(src, src_stride, ref, ref_stride);
        case 32: return sad_32x32_neon_u8(src, src_stride, ref, ref_stride);
        case 64: return sad_64x64_neon_u8(src, src_stride, ref, ref_stride);
        default: return sad_block_scalar_u8(src, src_stride, ref, ref_stride, block_size);
    }
}

uint32_t sad_block_neon_u16(const uint16_t* src, uint32_t src_stride,
                            const uint16_t* ref, uint32_t ref_stride,
                            uint32_t block_size) {
    uint32x4_t acc = vdupq_n_u32(0);
    for (uint32_t r = 0; r < block_size; ++r) {
        for (uint32_t c = 0; c < block_size; c += 8) {
            uint16x8_t diff = vabdq_u16(vld1q_u16(src + c), vld1q_u16(ref + c));
            acc             = vpadalq_u16(acc, diff);
        }
        src += src_stride;
        ref += ref_stride;
    }
    return vaddvq_u32(acc);
}

uint64_t ssd_block_neon_u8(const uint8_t* src, uint32_t src_stride,
                           const uint8_t* ref, uint32_t ref_stride,
                           uint32_t block_size) {
#if defined(__ARM_FEATURE_DOTPROD)
    if (block_size >= 16) {
        uint32x4_t acc = vdupq_n_u32(0);
        for (uint32_t r = 0; r < block_size; ++r) {
            for (uint32_t c = 0; c < block_size; c += 16) {
                uint8x16_t d = vabdq_u8(vld1q_u8(src + c), vld1q_u8(ref + c));
                acc          = vdotq_u32(acc, d, d);
            }
            src += src_stride;
            ref += ref_stride;
        }
        return static_cast<uint64_t>(vaddvq_u32(acc));
    }
#endif
    uint32x4_t acc = vdupq_n_u32(0);
    for (uint32_t r = 0; r < block_size; ++r) {
        for (uint32_t c = 0; c < block_size; c += 8) {
            uint8x8_t  d  = vabd_u8(vld1_u8(src + c), vld1_u8(ref + c));
            uint16x8_t sq = vmull_u8(d, d);
            acc           = vpadalq_u16(acc, sq);
        }
        src += src_stride;
        ref += ref_stride;
    }
    return static_cast<uint64_t>(vaddvq_u32(acc));
}

uint64_t ssd_block_neon_u16(const uint16_t* src, uint32_t src_stride,
                            const uint16_t* ref, uint32_t ref_stride,
                            uint32_t block_size) {
    uint64_t total = 0;
    for (uint32_t r = 0; r < block_size; ++r) {
        uint32x4_t row_lo = vdupq_n_u32(0);
        uint32x4_t row_hi = vdupq_n_u32(0);
        for (uint32_t c = 0; c < block_size; c += 8) {
            uint16x8_t d = vabdq_u16(vld1q_u16(src + c), vld1q_u16(ref + c));
            row_lo       = vmlal_u16(row_lo, vget_low_u16(d), vget_low_u16(d));
            row_hi       = vmlal_u16(row_hi, vget_high_u16(d), vget_high_u16(d));
        }
        total += static_cast<uint64_t>(vaddvq_u32(row_lo)) + static_cast<uint64_t>(vaddvq_u32(row_hi));
        src += src_stride;
        ref += ref_stride;
    }
    return total;
}

#else

uint32_t sad_block_neon_u8(const uint8_t* src, uint32_t src_stride,
                           const uint8_t* ref, uint32_t ref_stride, uint32_t block_size) {
    return sad_block_scalar_u8(src, src_stride, ref, ref_stride, block_size);
}
uint32_t sad_block_neon_u16(const uint16_t* src, uint32_t src_stride,
                            const uint16_t* ref, uint32_t ref_stride, uint32_t block_size) {
    return sad_block_scalar_u16(src, src_stride, ref, ref_stride, block_size);
}
uint64_t ssd_block_neon_u8(const uint8_t* src, uint32_t src_stride,
                           const uint8_t* ref, uint32_t ref_stride, uint32_t block_size) {
    return ssd_block_scalar_u8(src, src_stride, ref, ref_stride, block_size);
}
uint64_t ssd_block_neon_u16(const uint16_t* src, uint32_t src_stride,
                            const uint16_t* ref, uint32_t ref_stride, uint32_t block_size) {
    return ssd_block_scalar_u16(src, src_stride, ref, ref_stride, block_size);
}

#endif

void batch_sad_neon_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                       const BlockPairDesc* pairs, uint32_t num_pairs,
                       BlockSize block_size, uint32_t* out_sad, uint32_t num_threads) {
    const uint32_t B = static_cast<uint32_t>(block_size);
    get_pool().parallel_for(num_pairs, num_threads, [&](uint32_t start, uint32_t end) {
        for (uint32_t i = start; i < end; ++i) {
            const auto& p = pairs[i];
            out_sad[i] = sad_block_neon_u8(src.data + p.src_y * src.stride + p.src_x, src.stride,
                                           ref.data + p.ref_y * ref.stride + p.ref_x, ref.stride, B);
        }
    });
}

void batch_sad_neon_u16(const FramePlaneViewU16& src, const FramePlaneViewU16& ref,
                        const BlockPairDesc* pairs, uint32_t num_pairs,
                        BlockSize block_size, uint32_t* out_sad, uint32_t num_threads) {
    const uint32_t B = static_cast<uint32_t>(block_size);
    get_pool().parallel_for(num_pairs, num_threads, [&](uint32_t start, uint32_t end) {
        for (uint32_t i = start; i < end; ++i) {
            const auto& p = pairs[i];
            out_sad[i] = sad_block_neon_u16(src.data + p.src_y * src.stride + p.src_x, src.stride,
                                            ref.data + p.ref_y * ref.stride + p.ref_x, ref.stride, B);
        }
    });
}

void batch_ssd_neon_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                       const BlockPairDesc* pairs, uint32_t num_pairs,
                       BlockSize block_size, uint64_t* out_ssd, uint32_t num_threads) {
    const uint32_t B = static_cast<uint32_t>(block_size);
    get_pool().parallel_for(num_pairs, num_threads, [&](uint32_t start, uint32_t end) {
        for (uint32_t i = start; i < end; ++i) {
            const auto& p = pairs[i];
            out_ssd[i] = ssd_block_neon_u8(src.data + p.src_y * src.stride + p.src_x, src.stride,
                                           ref.data + p.ref_y * ref.stride + p.ref_x, ref.stride, B);
        }
    });
}

void batch_ssd_neon_u16(const FramePlaneViewU16& src, const FramePlaneViewU16& ref,
                        const BlockPairDesc* pairs, uint32_t num_pairs,
                        BlockSize block_size, uint64_t* out_ssd, uint32_t num_threads) {
    const uint32_t B = static_cast<uint32_t>(block_size);
    get_pool().parallel_for(num_pairs, num_threads, [&](uint32_t start, uint32_t end) {
        for (uint32_t i = start; i < end; ++i) {
            const auto& p = pairs[i];
            out_ssd[i] = ssd_block_neon_u16(src.data + p.src_y * src.stride + p.src_x, src.stride,
                                            ref.data + p.ref_y * ref.stride + p.ref_x, ref.stride, B);
        }
    });
}

void me_full_search_neon_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                            const SearchBlockDesc* blocks, uint32_t num_blocks,
                            BlockSize block_size, int32_t search_rx, int32_t search_ry,
                            MotionVectorResult* out_mvs, uint32_t num_threads) {
    const uint32_t B     = static_cast<uint32_t>(block_size);
    const int32_t  max_x = static_cast<int32_t>(src.width) - static_cast<int32_t>(B);
    const int32_t  max_y = static_cast<int32_t>(src.height) - static_cast<int32_t>(B);

    get_pool().parallel_for(num_blocks, num_threads, [&](uint32_t start, uint32_t end) {
        for (uint32_t i = start; i < end; ++i) {
            const auto& blk = blocks[i];
            const int32_t ref_x0 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x - search_rx, 0, max_x);
            const int32_t ref_y0 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y - search_ry, 0, max_y);
            const int32_t ref_x1 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x + search_rx, 0, max_x);
            const int32_t ref_y1 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y + search_ry, 0, max_y);

            const uint8_t* src_ptr = src.data + blk.src_y * src.stride + blk.src_x;
            uint32_t best_sad      = std::numeric_limits<uint32_t>::max();
            int16_t  best_mvx      = 0;
            int16_t  best_mvy      = 0;

            for (int32_t ry = ref_y0; ry <= ref_y1; ++ry) {
                const uint8_t* ref_row = ref.data + static_cast<uint32_t>(ry) * ref.stride;
                int32_t rx = ref_x0;
#if METALAV1_ARM_NEON
                for (; rx + 3 <= ref_x1; rx += 4) {
                    uint32x4_t s4 = sad_block_4d_neon_u8(src_ptr, src.stride, ref_row + rx, ref.stride, B);
                    uint32_t vals[4];
                    vst1q_u32(vals, s4);
                    for (int k = 0; k < 4; ++k) {
                        if (vals[k] < best_sad) {
                            best_sad = vals[k];
                            best_mvx = static_cast<int16_t>((rx + k) - static_cast<int32_t>(blk.src_x));
                            best_mvy = static_cast<int16_t>(ry - static_cast<int32_t>(blk.src_y));
                        }
                    }
                }
#endif
                for (; rx <= ref_x1; ++rx) {
                    uint32_t sad = sad_block_neon_u8(src_ptr, src.stride, ref_row + rx, ref.stride, B);
                    if (sad < best_sad) {
                        best_sad = sad;
                        best_mvx = static_cast<int16_t>(rx - static_cast<int32_t>(blk.src_x));
                        best_mvy = static_cast<int16_t>(ry - static_cast<int32_t>(blk.src_y));
                    }
                }
            }
            out_mvs[i] = MotionVectorResult{best_mvx, best_mvy, best_sad};
        }
    });
}

void me_full_search_neon_u16(const FramePlaneViewU16& src, const FramePlaneViewU16& ref,
                             const SearchBlockDesc* blocks, uint32_t num_blocks,
                             BlockSize block_size, int32_t search_rx, int32_t search_ry,
                             MotionVectorResult* out_mvs, uint32_t num_threads) {
    const uint32_t B     = static_cast<uint32_t>(block_size);
    const int32_t  max_x = static_cast<int32_t>(src.width) - static_cast<int32_t>(B);
    const int32_t  max_y = static_cast<int32_t>(src.height) - static_cast<int32_t>(B);

    get_pool().parallel_for(num_blocks, num_threads, [&](uint32_t start, uint32_t end) {
        for (uint32_t i = start; i < end; ++i) {
            const auto& blk = blocks[i];
            const int32_t ref_x0 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x - search_rx, 0, max_x);
            const int32_t ref_y0 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y - search_ry, 0, max_y);
            const int32_t ref_x1 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x + search_rx, 0, max_x);
            const int32_t ref_y1 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y + search_ry, 0, max_y);

            const uint16_t* src_ptr = src.data + blk.src_y * src.stride + blk.src_x;
            uint32_t best_sad       = std::numeric_limits<uint32_t>::max();
            int16_t  best_mvx       = 0;
            int16_t  best_mvy       = 0;

            for (int32_t ry = ref_y0; ry <= ref_y1; ++ry) {
                const uint16_t* ref_row = ref.data + static_cast<uint32_t>(ry) * ref.stride;
                int32_t rx = ref_x0;
#if METALAV1_ARM_NEON
                for (; rx + 3 <= ref_x1; rx += 4) {
                    uint32x4_t s4 = sad_block_4d_neon_u16(src_ptr, src.stride, ref_row + rx, ref.stride, B);
                    uint32_t vals[4];
                    vst1q_u32(vals, s4);
                    for (int k = 0; k < 4; ++k) {
                        if (vals[k] < best_sad) {
                            best_sad = vals[k];
                            best_mvx = static_cast<int16_t>((rx + k) - static_cast<int32_t>(blk.src_x));
                            best_mvy = static_cast<int16_t>(ry - static_cast<int32_t>(blk.src_y));
                        }
                    }
                }
#endif
                for (; rx <= ref_x1; ++rx) {
                    uint32_t sad = sad_block_neon_u16(src_ptr, src.stride, ref_row + rx, ref.stride, B);
                    if (sad < best_sad) {
                        best_sad = sad;
                        best_mvx = static_cast<int16_t>(rx - static_cast<int32_t>(blk.src_x));
                        best_mvy = static_cast<int16_t>(ry - static_cast<int32_t>(blk.src_y));
                    }
                }
            }
            out_mvs[i] = MotionVectorResult{best_mvx, best_mvy, best_sad};
        }
    });
}

void me_sb64_multip_neon_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                            const SearchBlockDesc* sb_blocks, uint32_t num_sbs,
                            int32_t search_rx, int32_t search_ry,
                            Sb64MultiPartitionResult* out_results, uint32_t num_threads) {
    const int32_t max_x = static_cast<int32_t>(src.width) - 64;
    const int32_t max_y = static_cast<int32_t>(src.height) - 64;

    get_pool().parallel_for(num_sbs, num_threads, [&](uint32_t start, uint32_t end) {
        for (uint32_t sbi = start; sbi < end; ++sbi) {
            const auto& blk = sb_blocks[sbi];
            auto& res       = out_results[sbi];
            for (uint32_t p = 0; p < kSb64PartitionCount; ++p) {
                res.partitions[p] = MotionVectorResult{0, 0, std::numeric_limits<uint32_t>::max()};
            }

            const int32_t ref_x0 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x - search_rx, 0, max_x);
            const int32_t ref_y0 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y - search_ry, 0, max_y);
            const int32_t ref_x1 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x + search_rx, 0, max_x);
            const int32_t ref_y1 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y + search_ry, 0, max_y);

            for (int32_t ry = ref_y0; ry <= ref_y1; ++ry) {
                for (int32_t rx = ref_x0; rx <= ref_x1; ++rx) {
                    const int16_t mvx = static_cast<int16_t>(rx - static_cast<int32_t>(blk.src_x));
                    const int16_t mvy = static_cast<int16_t>(ry - static_cast<int32_t>(blk.src_y));

                    uint32_t sad8[64];
                    for (uint32_t by = 0; by < 8; ++by) {
                        const uint8_t* s_row_base = src.data + (blk.src_y + by * 8) * src.stride + blk.src_x;
                        const uint8_t* r_row_base = ref.data + (static_cast<uint32_t>(ry) + by * 8) * ref.stride +
                                                    static_cast<uint32_t>(rx);
                        for (uint32_t bx = 0; bx < 8; ++bx) {
                            uint32_t idx = by * 8 + bx;
                            uint32_t s   = sad_block_neon_u8(s_row_base + bx * 8, src.stride,
                                                             r_row_base + bx * 8, ref.stride, 8);
                            sad8[idx] = s;
                            if (s < res.partitions[kSb64Offset8x8 + idx].sad) {
                                res.partitions[kSb64Offset8x8 + idx] = MotionVectorResult{mvx, mvy, s};
                            }
                        }
                    }

                    uint32_t sad16[16];
                    for (uint32_t by = 0; by < 4; ++by) {
                        for (uint32_t bx = 0; bx < 4; ++bx) {
                            uint32_t idx = by * 4 + bx;
                            uint32_t s   = sad8[(by * 2) * 8 + bx * 2] +
                                           sad8[(by * 2) * 8 + bx * 2 + 1] +
                                           sad8[(by * 2 + 1) * 8 + bx * 2] +
                                           sad8[(by * 2 + 1) * 8 + bx * 2 + 1];
                            sad16[idx] = s;
                            if (s < res.partitions[kSb64Offset16x16 + idx].sad) {
                                res.partitions[kSb64Offset16x16 + idx] = MotionVectorResult{mvx, mvy, s};
                            }
                        }
                    }

                    uint32_t sad32[4];
                    for (uint32_t by = 0; by < 2; ++by) {
                        for (uint32_t bx = 0; bx < 2; ++bx) {
                            uint32_t idx = by * 2 + bx;
                            uint32_t s   = sad16[(by * 2) * 4 + bx * 2] +
                                           sad16[(by * 2) * 4 + bx * 2 + 1] +
                                           sad16[(by * 2 + 1) * 4 + bx * 2] +
                                           sad16[(by * 2 + 1) * 4 + bx * 2 + 1];
                            sad32[idx] = s;
                            if (s < res.partitions[kSb64Offset32x32 + idx].sad) {
                                res.partitions[kSb64Offset32x32 + idx] = MotionVectorResult{mvx, mvy, s};
                            }
                        }
                    }

                    uint32_t sad64 = sad32[0] + sad32[1] + sad32[2] + sad32[3];
                    if (sad64 < res.partitions[kSb64Offset64x64].sad) {
                        res.partitions[kSb64Offset64x64] = MotionVectorResult{mvx, mvy, sad64};
                    }
                }
            }
        }
    });
}

void hme_2level_neon_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                        BlockSize block_size, int32_t coarse_rx, int32_t coarse_ry,
                        int32_t fine_rx, int32_t fine_ry,
                        MotionVectorResult* out_mvs, uint32_t num_threads) {
    const uint32_t B        = static_cast<uint32_t>(block_size);
    const uint32_t blocks_x = src.width / B;
    const uint32_t blocks_y = src.height / B;
    const uint32_t half_w   = src.width / 2;
    const uint32_t half_h   = src.height / 2;
    const uint32_t half_B   = B / 2;

    std::vector<uint8_t> src_half(static_cast<size_t>(half_w) * half_h);
    std::vector<uint8_t> ref_half(static_cast<size_t>(half_w) * half_h);

    auto downsample_mt = [&](const FramePlaneViewU8& in, uint8_t* out) {
        get_pool().parallel_for(half_h, num_threads, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                uint32_t sy0 = std::min(y * 2, in.height - 1);
                uint32_t sy1 = std::min(y * 2 + 1, in.height - 1);
                const uint8_t* r0 = in.data + sy0 * in.stride;
                const uint8_t* r1 = in.data + sy1 * in.stride;
                uint8_t* dst_row  = out + y * half_w;
                uint32_t x = 0;
#if METALAV1_ARM_NEON
                for (; x + 8 <= half_w && (x * 2 + 15) < in.width; x += 8) {
                    uint8x16_t p0 = vld1q_u8(r0 + x * 2);
                    uint8x16_t p1 = vld1q_u8(r1 + x * 2);
                    uint16x8_t s0 = vpaddlq_u8(p0);
                    uint16x8_t s1 = vpaddlq_u8(p1);
                    uint16x8_t s  = vaddq_u16(s0, s1);
                    uint8x8_t avg = vrshrn_n_u16(s, 2);
                    vst1_u8(dst_row + x, avg);
                }
#endif
                for (; x < half_w; ++x) {
                    uint32_t sx0 = std::min(x * 2, in.width - 1);
                    uint32_t sx1 = std::min(x * 2 + 1, in.width - 1);
                    uint32_t sum = static_cast<uint32_t>(r0[sx0]) + static_cast<uint32_t>(r0[sx1]) +
                                   static_cast<uint32_t>(r1[sx0]) + static_cast<uint32_t>(r1[sx1]) + 2u;
                    dst_row[x] = static_cast<uint8_t>(sum >> 2);
                }
            }
        });
    };

    downsample_mt(src, src_half.data());
    downsample_mt(ref, ref_half.data());

    const uint32_t num_blocks = blocks_x * blocks_y;
    std::vector<SearchBlockDesc> coarse_blocks(num_blocks);
    std::vector<MotionVectorResult> coarse_mvs(num_blocks);
    for (uint32_t by = 0; by < blocks_y; ++by) {
        for (uint32_t bx = 0; bx < blocks_x; ++bx) {
            coarse_blocks[by * blocks_x + bx] = SearchBlockDesc{bx * half_B, by * half_B, 0, 0, 0};
        }
    }

    FramePlaneViewU8 src_hv{src_half.data(), half_w, half_h, half_w};
    FramePlaneViewU8 ref_hv{ref_half.data(), half_w, half_h, half_w};
    me_full_search_neon_u8(src_hv, ref_hv, coarse_blocks.data(), num_blocks,
                           static_cast<BlockSize>(half_B), coarse_rx, coarse_ry, coarse_mvs.data(), num_threads);

    std::vector<SearchBlockDesc> fine_blocks(num_blocks);
    for (uint32_t by = 0; by < blocks_y; ++by) {
        for (uint32_t bx = 0; bx < blocks_x; ++bx) {
            uint32_t idx     = by * blocks_x + bx;
            fine_blocks[idx] = SearchBlockDesc{
                bx * B, by * B,
                static_cast<int16_t>(coarse_mvs[idx].mvx * 2),
                static_cast<int16_t>(coarse_mvs[idx].mvy * 2),
                0
            };
        }
    }

    me_full_search_neon_u8(src, ref, fine_blocks.data(), num_blocks,
                           block_size, fine_rx, fine_ry, out_mvs, num_threads);

    // Explicit (0,0) candidate check matching GPU hme_fine_refine_u8
    const int32_t max_x = static_cast<int32_t>(src.width) - static_cast<int32_t>(B);
    const int32_t max_y = static_cast<int32_t>(src.height) - static_cast<int32_t>(B);
    get_pool().parallel_for(num_blocks, num_threads, [&](uint32_t start, uint32_t end) {
        for (uint32_t i = start; i < end; ++i) {
            const auto& blk = fine_blocks[i];
            const int32_t ref_x0 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x - fine_rx, 0, max_x);
            const int32_t ref_y0 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y - fine_ry, 0, max_y);
            const int32_t ref_x1 = clamp_i32(static_cast<int32_t>(blk.src_x) + blk.center_x + fine_rx, 0, max_x);
            const int32_t ref_y1 = clamp_i32(static_cast<int32_t>(blk.src_y) + blk.center_y + fine_ry, 0, max_y);

            const bool zero_in_window = (static_cast<int32_t>(blk.src_x) >= ref_x0 &&
                                         static_cast<int32_t>(blk.src_x) <= ref_x1 &&
                                         static_cast<int32_t>(blk.src_y) >= ref_y0 &&
                                         static_cast<int32_t>(blk.src_y) <= ref_y1);
            if (!zero_in_window) {
                uint32_t zsad = sad_block_neon_u8(
                    src.data + blk.src_y * src.stride + blk.src_x, src.stride,
                    ref.data + blk.src_y * ref.stride + blk.src_x, ref.stride, B);
                if (zsad < out_mvs[i].sad) {
                    out_mvs[i] = MotionVectorResult{0, 0, zsad};
                }
            }
        }
    });
}

}  // namespace metalav1
