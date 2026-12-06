// MetalAV1 exact GPU HME runtime (see include/metalav1/svt_hme_bridge.h).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>

#include "metalav1/svt_hme_bridge.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct SadLoopJobGPU {
    uint32_t src_off;
    uint32_t ref_off;
    uint32_t src_stride;
    uint32_t ref_stride;
    uint32_t src_stride_raw;
    uint16_t block_w;
    uint16_t block_h;
    int16_t  sa_w;
    int16_t  sa_h;
    uint32_t skip_search_line;
};
static_assert(sizeof(SadLoopJobGPU) == 32, "layout must match svt_sad_loop.metal");

struct SadLoopResultGPU {
    uint32_t best_sad;
    int16_t  x;
    int16_t  y;
};
static_assert(sizeof(SadLoopResultGPU) == 8, "layout must match svt_sad_loop.metal");

constexpr uint32_t kThreads   = 64;
static_assert(METALAV1_HME_TILE_SAMPLES * 2 == 6144, "must match kTileBytes in svt_sad_loop.metal");
constexpr size_t   kMaxFrames = 160;
constexpr int      kMaxDefaultPreset = 5;

using Clock = std::chrono::steady_clock;

std::string resolve_metallib() {
    namespace fs = std::filesystem;
    if (const char* p = std::getenv("METALAV1_METALLIB")) {
        if (*p && fs::exists(p)) return p;
    }
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    if (size > 0) {
        std::string exe(size, '\0');
        if (_NSGetExecutablePath(exe.data(), &size) == 0) {
            fs::path lib = fs::path(exe.c_str()).parent_path() / "metalav1_kernels.metallib";
            if (fs::exists(lib)) return lib.string();
        }
    }
#ifdef METALAV1_DEFAULT_METALLIB_PATH
    if (fs::exists(METALAV1_DEFAULT_METALLIB_PATH)) return METALAV1_DEFAULT_METALLIB_PATH;
#endif
    return {};
}

bool same_key(const MetalAv1SadLoopJob& a, const MetalAv1SadLoopJob& b) {
    return a.src == b.src && a.ref == b.ref && a.src_stride == b.src_stride && a.ref_stride == b.ref_stride &&
           a.src_stride_raw == b.src_stride_raw && a.block_w == b.block_w && a.block_h == b.block_h &&
           a.sa_w == b.sa_w && a.sa_h == b.sa_h && a.skip_search_line == b.skip_search_line;
}

struct Frame {
    uint64_t                              picture_number = 0;
    std::vector<MetalAv1SadLoopJob>       jobs;
    std::vector<std::vector<uint32_t>>    sb_jobs;  // job indices per 64x64 block
    id<MTLBuffer>                         arena  = nil;
    id<MTLBuffer>                         gjobs  = nil;
    id<MTLBuffer>                         out    = nil;
    id<MTLCommandBuffer>                  cb     = nil;
    std::atomic<bool>                     done{false};
    std::atomic<bool>                     failed{false};
};

class ExactHme {
public:
    static ExactHme& instance() {
        static ExactHme inst;
        return inst;
    }

    bool enabled() {
        std::call_once(init_once_, [this] { init(); });
        return enabled_ && active_.load(std::memory_order_acquire);
    }

    // Preset default: on at enc_mode <= kMaxDefaultPreset, where it measured faster (P2 +5%,
    // P4 +4-11%); at faster presets the per-picture job enumeration on the picture-decision thread
    // costs more than the offload saves (P10 -9%). METALAV1_ME_EXACT=1/0 overrides.
    void configure(int enc_mode) {
        std::call_once(init_once_, [this] { init(); });
        if (!env_set_) active_.store(enc_mode <= kMaxDefaultPreset, std::memory_order_release);
    }

    int submit(uint64_t pic, uint32_t num_sbs, const MetalAv1PlaneDesc* planes, uint32_t num_planes,
               const MetalAv1SadLoopJob* jobs, uint32_t num_jobs) {
        if (!enabled() || num_jobs == 0 || num_sbs == 0) return 0;
        {
            // The picture-decision hook can run twice for a picture (mini-GOP pre-submission, then
            // the per-picture hook); the first submission stands.
            std::lock_guard<std::mutex> lk(mtx_);
            if (frames_.count(pic)) return 1;
        }
        const auto t0 = Clock::now();

        // Lay the planes out in one arena (whole padded allocations, so negative offsets work).
        struct PlaneMap {
            const uint8_t* base;
            size_t         bytes;
            size_t         arena_off;
        };
        std::vector<PlaneMap> maps;
        size_t                total = 0;
        for (uint32_t i = 0; i < num_planes; ++i) {
            const MetalAv1PlaneDesc& p = planes[i];
            if (!p.y_buffer || !p.stride) continue;
            const uint8_t* base  = p.y_buffer - (size_t)p.border * p.stride - p.border;
            const size_t   bytes = (size_t)p.stride * (p.height + 2u * p.border);
            bool dup = false;
            for (const auto& m : maps) dup |= (m.base == base);
            if (dup) continue;
            maps.push_back({base, bytes, total});
            total += (bytes + 63u) & ~size_t(63u);
        }
        if (maps.empty() || total > 0xFFFFFFFFull) return 0;

        auto f            = std::make_shared<Frame>();
        f->picture_number = pic;
        f->sb_jobs.resize(num_sbs);
        f->jobs.reserve(num_jobs);

        std::vector<SadLoopJobGPU> gjobs;
        gjobs.reserve(num_jobs);
        auto locate = [&](const uint8_t* first, const uint8_t* last, size_t* off) -> bool {
            for (const auto& m : maps) {
                if (first >= m.base && last < m.base + m.bytes) {
                    *off = m.arena_off + (size_t)(first - m.base);
                    return true;
                }
            }
            return false;
        };
        for (uint32_t i = 0; i < num_jobs; ++i) {
            const MetalAv1SadLoopJob& j = jobs[i];
            // block_h < 2: SVT's NEON kernel differs from its C reference for some 1-row blocks; leave
            // those (rare: 8-row partial superblocks) to the CPU.
            if (j.sb_index >= num_sbs || j.sa_w <= 0 || j.sa_h <= 0 || j.block_w == 0 || j.block_w > 16 ||
                j.block_h < 2 || j.block_h > 16 || j.src_stride_raw == 0 ||
                (j.ref_stride != j.src_stride_raw && j.ref_stride != 2 * j.src_stride_raw)) {
                continue;
            }
            {
                // The kernel stages at least one 4-position strip: (4 + block) x (block reach) samples.
                const uint32_t tile_w = (1u + ((j.block_w + 3u) >> 2)) << 2;
                const uint32_t reach  = j.block_h;  // rows of one search-row phase
                if (tile_w * reach > METALAV1_HME_TILE_SAMPLES) continue;
            }
            const uint8_t* src_last = j.src + (size_t)(j.block_h - 1) * j.src_stride + (j.block_w - 1);
            const uint8_t* ref_last = j.ref + (size_t)(j.sa_h - 1) * j.src_stride_raw + (size_t)(j.sa_w - 1) +
                                      (size_t)(j.block_h - 1) * j.ref_stride + (j.block_w - 1);
            size_t src_off = 0, ref_off = 0;
            if (!locate(j.src, src_last, &src_off) || !locate(j.ref, ref_last, &ref_off)) continue;
            SadLoopJobGPU g;
            g.src_off          = (uint32_t)src_off;
            g.ref_off          = (uint32_t)ref_off;
            g.src_stride       = j.src_stride;
            g.ref_stride       = j.ref_stride;
            g.src_stride_raw   = j.src_stride_raw;
            g.block_w          = j.block_w;
            g.block_h          = j.block_h;
            g.sa_w             = j.sa_w;
            g.sa_h             = j.sa_h;
            g.skip_search_line = j.skip_search_line;
            work_px_.fetch_add((uint64_t)j.sa_w * j.sa_h * j.block_w * j.block_h, std::memory_order_relaxed);
            f->sb_jobs[j.sb_index].push_back((uint32_t)f->jobs.size());
            f->jobs.push_back(j);
            gjobs.push_back(g);
        }
        if (gjobs.empty()) return 0;

        @autoreleasepool {
            f->arena = [device_ newBufferWithLength:total options:MTLResourceStorageModeShared];
            f->gjobs = [device_ newBufferWithBytes:gjobs.data()
                                            length:gjobs.size() * sizeof(SadLoopJobGPU)
                                           options:MTLResourceStorageModeShared];
            f->out   = [device_ newBufferWithLength:gjobs.size() * sizeof(SadLoopResultGPU)
                                          options:MTLResourceStorageModeShared];
            if (f->arena == nil || f->gjobs == nil || f->out == nil) return 0;
            uint8_t* dst = static_cast<uint8_t*>([f->arena contents]);
            for (const auto& m : maps) std::memcpy(dst + m.arena_off, m.base, m.bytes);

            const uint32_t n = (uint32_t)gjobs.size();
            f->cb            = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [f->cb computeCommandEncoder];
            [enc setComputePipelineState:pso_];
            [enc setBuffer:f->arena offset:0 atIndex:0];
            [enc setBuffer:f->gjobs offset:0 atIndex:1];
            [enc setBuffer:f->out offset:0 atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            static const int repeat = [] {
                const char* r = std::getenv("METALAV1_HME_REPEAT");  // benchmarking: N dispatches per frame
                return r ? std::max(1, std::atoi(r)) : 1;
            }();
            for (int rep = 0; rep < repeat; ++rep)
                [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
            [enc endEncoding];
            std::shared_ptr<Frame> keep = f;  // the handler must never outlive its frame
            auto                   self = this;
            [f->cb addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                if (cb.status != MTLCommandBufferStatusCompleted) keep->failed.store(true);
                const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                self->gpu_us_.fetch_add((uint64_t)(ms * 1000.0), std::memory_order_relaxed);
                keep->done.store(true, std::memory_order_release);
            }];
            [f->cb commit];
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (frames_.size() >= kMaxFrames) {
                auto oldest = frames_.begin();
                for (auto it = frames_.begin(); it != frames_.end(); ++it)
                    if (it->first < oldest->first) oldest = it;
                frames_.erase(oldest);
            }
            frames_[pic] = f;
        }
        frames_submitted_.fetch_add(1, std::memory_order_relaxed);
        jobs_submitted_.fetch_add(gjobs.size(), std::memory_order_relaxed);
        submit_us_.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count(),
                             std::memory_order_relaxed);
        return 1;
    }

    int lookup(uint64_t pic, const MetalAv1SadLoopJob* key, uint64_t* best_sad, int16_t* x, int16_t* y) {
        std::shared_ptr<Frame> f;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = frames_.find(pic);
            if (it != frames_.end()) f = it->second;
        }
        if (!f || key->sb_index >= f->sb_jobs.size()) {
            misses_.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        for (uint32_t idx : f->sb_jobs[key->sb_index]) {
            if (!same_key(f->jobs[idx], *key)) continue;
            if (!f->done.load(std::memory_order_acquire)) {
                // GPU and CPU compute identical results, so instead of stalling an ME thread the
                // CPU kernel runs whenever the GPU is behind (output is the same either way).
                if (!wait_for_gpu_) {
                    not_ready_.fetch_add(1, std::memory_order_relaxed);
                    return 0;
                }
                const auto t0 = Clock::now();
                [f->cb waitUntilCompleted];
                wait_us_.fetch_add(
                    (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count(),
                    std::memory_order_relaxed);
                waits_.fetch_add(1, std::memory_order_relaxed);
            }
            if (f->failed.load()) break;
            const SadLoopResultGPU r = static_cast<const SadLoopResultGPU*>([f->out contents])[idx];
            if (r.best_sad == 0xFFFFFFFFu) break;
            *best_sad = r.best_sad;
            *x        = r.x;
            *y        = r.y;
            hits_.fetch_add(1, std::memory_order_relaxed);
            return 1;
        }
        misses_.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    void release(uint64_t pic) {
        std::shared_ptr<Frame> f;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = frames_.find(pic);
            if (it == frames_.end()) return;
            f = it->second;
            frames_.erase(it);
        }
        if (f && f->cb != nil && !f->done.load()) [f->cb waitUntilCompleted];
    }

    void count_verify(int mismatch) {
        verified_.fetch_add(1, std::memory_order_relaxed);
        if (mismatch) mismatches_.fetch_add(1, std::memory_order_relaxed);
    }

    ~ExactHme() {
        if (!enabled_) return;
        const char* s = std::getenv("METALAV1_STATS");
        const uint64_t ver = verified_.load();
        if ((s && std::atoi(s)) || ver) {
            const uint64_t fr = frames_submitted_.load();
            std::fprintf(stderr,
                         "[MetalAV1 exact HME] frames=%llu jobs=%llu hits=%llu misses=%llu (gpu not ready: %llu) | gpu=%.2f ms/frame "
                         "submit=%.2f ms/frame cpu_wait=%.2f ms total (%llu waits)",
                         (unsigned long long)fr, (unsigned long long)jobs_submitted_.load(),
                         (unsigned long long)hits_.load(), (unsigned long long)misses_.load(),
                         (unsigned long long)not_ready_.load(),
                         fr ? gpu_us_.load() / 1000.0 / fr : 0.0, fr ? submit_us_.load() / 1000.0 / fr : 0.0,
                         wait_us_.load() / 1000.0, (unsigned long long)waits_.load());
            std::fprintf(stderr, " | %.2f Gabsdiff/frame", fr ? work_px_.load() / 1e9 / fr : 0.0);
            if (ver) {
                std::fprintf(stderr, " | verify: %llu checked, %llu mismatches", (unsigned long long)ver,
                             (unsigned long long)mismatches_.load());
            }
            std::fprintf(stderr, "\n");
        }
    }

private:
    void init() {
        const char* g = std::getenv("METALAV1_GPU");
        if (g && std::atoi(g) == 0) return;
        const char* e = std::getenv("METALAV1_ME_EXACT");
        if (e && std::atoi(e) == 0) return;
        env_set_ = e != nullptr;
        const char* w = std::getenv("METALAV1_HME_WAIT");  // 1 = always wait for the GPU (testing)
        wait_for_gpu_ = w && std::atoi(w) != 0;
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (device_ == nil) return;
            const std::string path = resolve_metallib();
            if (path.empty()) return;
            NSError*       err = nil;
            id<MTLLibrary> lib = [device_ newLibraryWithURL:[NSURL fileURLWithPath:@(path.c_str())] error:&err];
            if (lib == nil) return;
            id<MTLFunction> fn = [lib newFunctionWithName:@"svt_sad_loop_u8"];
            if (fn == nil) return;
            pso_ = [device_ newComputePipelineStateWithFunction:fn error:&err];
            if (pso_ == nil || pso_.maxTotalThreadsPerThreadgroup < kThreads) return;
            queue_ = [device_ newCommandQueueWithMaxCommandBufferCount:256];
            if (queue_ == nil) return;
        }
        enabled_ = true;
    }

    std::once_flag                                       init_once_;
    bool                                                 enabled_ = false;
    bool                                                 wait_for_gpu_ = false;
    bool                                                 env_set_      = false;
    std::atomic<bool>                                    active_{true};  // preset default (configure())
    id<MTLDevice>                                        device_  = nil;
    id<MTLCommandQueue>                                  queue_   = nil;
    id<MTLComputePipelineState>                          pso_     = nil;
    std::mutex                                           mtx_;
    std::unordered_map<uint64_t, std::shared_ptr<Frame>> frames_;
    std::atomic<uint64_t> not_ready_{0}, work_px_{0}, frames_submitted_{0}, jobs_submitted_{0}, hits_{0}, misses_{0}, gpu_us_{0}, submit_us_{0},
        wait_us_{0}, waits_{0}, verified_{0}, mismatches_{0};
};

}  // namespace

extern "C" {

int metalav1_hme_exact_enabled(void) {
    return ExactHme::instance().enabled() ? 1 : 0;
}

void metalav1_hme_configure(int enc_mode) {
    ExactHme::instance().configure(enc_mode);
}

int metalav1_hme_submit(uint64_t picture_number, uint32_t num_sbs, const MetalAv1PlaneDesc* planes,
                        uint32_t num_planes, const MetalAv1SadLoopJob* jobs, uint32_t num_jobs) {
    return ExactHme::instance().submit(picture_number, num_sbs, planes, num_planes, jobs, num_jobs);
}

int metalav1_hme_lookup(uint64_t picture_number, const MetalAv1SadLoopJob* key, uint64_t* best_sad,
                        int16_t* x_search_center, int16_t* y_search_center) {
    return ExactHme::instance().lookup(picture_number, key, best_sad, x_search_center, y_search_center);
}

void metalav1_hme_release(uint64_t picture_number) {
    ExactHme::instance().release(picture_number);
}

void metalav1_hme_count_verify(int mismatch) {
    ExactHme::instance().count_verify(mismatch);
}

}  // extern "C"
