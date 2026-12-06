// MetalAV1 exact GPU CDEF strength search runtime (see include/metalav1/svt_cdef_bridge.h).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>

#include "metalav1/svt_cdef_bridge.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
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

struct CdefParamsGPU {
    uint32_t rec_off[3];
    uint32_t src_off[3];
    uint32_t stride[3];
    uint32_t width[3];
    uint32_t height[3];
    uint32_t mi_rows;
    uint32_t mi_cols;
    uint32_t nvfb;
    uint32_t nhfb;
    uint32_t num_strengths;
    int32_t  damping;
    uint32_t luma_sub;
    uint32_t pad;
    uint8_t  strength[64];
    uint8_t  uv_enabled[64];
};
static_assert(sizeof(CdefParamsGPU) == 15 * 4 + 8 * 4 + 128, "layout must match svt_cdef_search.metal");
static_assert(METALAV1_CDEF_MAX_STRENGTHS == 64, "must match CdefParamsGPU");

constexpr uint32_t kThreads         = 64;   // cdef_find_dir_u8
constexpr uint32_t kSearchThreads   = 256;  // cdef_search_u8 (kSearchThreads in the shader)
constexpr size_t   kMaxInFlight     = 32;  // frames between DLF and the end of their CDEF search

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

// Persistent per-frame GPU buffers, recycled through a pool (no per-frame Metal allocations once
// the pool is warm).
struct Slot {
    id<MTLBuffer> arena  = nil;
    id<MTLBuffer> params = nil;
    id<MTLBuffer> masks  = nil;
    id<MTLBuffer> dir    = nil;
    id<MTLBuffer> var    = nil;
    id<MTLBuffer> sse    = nil;
};

struct Frame {
    uint64_t                 picture_number = 0;
    uint32_t                 num_fbs        = 0;
    uint32_t                 num_strengths  = 0;
    std::unique_ptr<Slot>    slot;
    std::mutex               m;
    std::condition_variable  cv;
    bool                     done   = false;
    bool                     failed = false;
};

id<MTLBuffer> ensure(id<MTLDevice> dev, id<MTLBuffer> b, size_t bytes) {
    if (b != nil && b.length >= bytes) return b;
    return [dev newBufferWithLength:std::max<size_t>(bytes, 64) options:MTLResourceStorageModeShared];
}

class ExactCdef {
public:
    static ExactCdef& instance() {
        static ExactCdef inst;
        return inst;
    }

    bool enabled() {
        std::call_once(init_once_, [this] { init(); });
        return enabled_;
    }

    int submit(const MetalAv1CdefFrame& fr) {
        if (!enabled()) return 0;
        if (fr.num_strengths == 0 || fr.num_strengths > METALAV1_CDEF_MAX_STRENGTHS || fr.nvfb == 0 ||
            fr.nhfb == 0 || (fr.mi_rows & 1) || (fr.mi_cols & 1) || fr.mi_rows > fr.nvfb * 16 ||
            fr.mi_cols > fr.nhfb * 16 || !fr.fb_mask)
            return 0;
        for (int p = 0; p < 3; ++p)
            if (!fr.rec[p] || !fr.src[p] || !fr.rec_stride[p] || !fr.src_stride[p]) return 0;
        const auto t0 = Clock::now();

        // A re-encoded picture (recode loop) runs DLF again: its new recon replaces the old frame.
        release(fr.picture_number);

        CdefParamsGPU P{};
        size_t        total = 0;
        for (int p = 0; p < 3; ++p) {
            P.width[p]  = (fr.mi_cols * 4u) >> (p ? 1 : 0);
            P.height[p] = (fr.mi_rows * 4u) >> (p ? 1 : 0);
            P.stride[p] = (P.width[p] + 15u) & ~15u;
        }
        for (int p = 0; p < 3; ++p) {
            P.rec_off[p] = (uint32_t)total;
            total += (size_t)P.stride[p] * P.height[p];
        }
        for (int p = 0; p < 3; ++p) {
            P.src_off[p] = (uint32_t)total;
            total += (size_t)P.stride[p] * P.height[p];
        }
        if (total > 0xFFFFFFFFull) return 0;
        P.mi_rows       = fr.mi_rows;
        P.mi_cols       = fr.mi_cols;
        P.nvfb          = fr.nvfb;
        P.nhfb          = fr.nhfb;
        P.num_strengths = fr.num_strengths;
        P.damping       = fr.damping;
        P.luma_sub      = std::max(1u, fr.luma_sub);
        std::memcpy(P.strength, fr.strength, sizeof(P.strength));
        std::memcpy(P.uv_enabled, fr.uv_enabled, sizeof(P.uv_enabled));

        const uint32_t nfb = fr.nvfb * fr.nhfb;
        auto           f   = std::make_shared<Frame>();
        f->picture_number  = fr.picture_number;
        f->num_fbs         = nfb;
        f->num_strengths   = fr.num_strengths;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (frames_.size() >= kMaxInFlight) return 0;  // more frames in flight than expected: CPU
            if (!pool_.empty()) {
                f->slot = std::move(pool_.back());
                pool_.pop_back();
            }
        }
        if (!f->slot) f->slot = std::make_unique<Slot>();
        Slot& s = *f->slot;

        @autoreleasepool {
            s.arena  = ensure(device_, s.arena, total);
            s.params = ensure(device_, s.params, sizeof(P));
            s.masks  = ensure(device_, s.masks, nfb * sizeof(uint64_t));
            s.dir    = ensure(device_, s.dir, (size_t)nfb * 64);
            s.var    = ensure(device_, s.var, (size_t)nfb * 64 * sizeof(int32_t));
            s.sse    = ensure(device_, s.sse, (size_t)nfb * 3 * fr.num_strengths * sizeof(uint32_t));
            if (s.arena == nil || s.params == nil || s.masks == nil || s.dir == nil || s.var == nil || s.sse == nil) {
                recycle(std::move(f->slot));
                return 0;
            }
            uint8_t* a = static_cast<uint8_t*>([s.arena contents]);
            for (int p = 0; p < 3; ++p) {
                for (uint32_t y = 0; y < P.height[p]; ++y) {
                    std::memcpy(a + P.rec_off[p] + (size_t)y * P.stride[p], fr.rec[p] + (size_t)y * fr.rec_stride[p],
                                P.width[p]);
                    std::memcpy(a + P.src_off[p] + (size_t)y * P.stride[p], fr.src[p] + (size_t)y * fr.src_stride[p],
                                P.width[p]);
                }
            }
            std::memcpy([s.params contents], &P, sizeof(P));
            std::memcpy([s.masks contents], fr.fb_mask, nfb * sizeof(uint64_t));

            id<MTLCommandBuffer>         cb  = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:dir_pso_];
            [enc setBuffer:s.arena offset:0 atIndex:0];
            [enc setBuffer:s.params offset:0 atIndex:1];
            [enc setBuffer:s.masks offset:0 atIndex:2];
            [enc setBuffer:s.dir offset:0 atIndex:3];
            [enc setBuffer:s.var offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)nfb * 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
            [enc setComputePipelineState:search_pso_];
            [enc setBuffer:s.sse offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(nfb, 3, 1) threadsPerThreadgroup:MTLSizeMake(kSearchThreads, 1, 1)];
            [enc endEncoding];
            std::shared_ptr<Frame> keep = f;  // the handler must never outlive its frame
            auto                   self = this;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
                const double ms = (c.GPUEndTime - c.GPUStartTime) * 1000.0;
                self->gpu_us_.fetch_add((uint64_t)(ms * 1000.0), std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk(keep->m);
                    keep->failed = c.status != MTLCommandBufferStatusCompleted;
                    keep->done   = true;
                }
                keep->cv.notify_all();
            }];
            [cb commit];
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            frames_[fr.picture_number] = f;
        }
        frames_submitted_.fetch_add(1, std::memory_order_relaxed);
        submit_us_.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count(),
                             std::memory_order_relaxed);
        return 1;
    }

    int fetch(uint64_t pic, uint32_t fb, MetalAv1CdefFb* out) {
        std::shared_ptr<Frame> f;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = frames_.find(pic);
            if (it != frames_.end()) f = it->second;
        }
        if (!f || fb >= f->num_fbs) {
            misses_.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        {
            std::unique_lock<std::mutex> lk(f->m);
            if (!f->done) {
                if (!wait_for_gpu_) {
                    // CPU and GPU produce identical results: search this filter block on the CPU
                    // rather than hold a CDEF thread (and the frame) back. In practice the segments
                    // start right after the submit, so this mode mostly measures the GPU's latency.
                    not_ready_.fetch_add(1, std::memory_order_relaxed);
                    return 0;
                }
                const auto t0 = Clock::now();
                f->cv.wait(lk, [&] { return f->done; });
                wait_us_.fetch_add(
                    (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count(),
                    std::memory_order_relaxed);
                waits_.fetch_add(1, std::memory_order_relaxed);
            }
            if (f->failed) {
                misses_.fetch_add(1, std::memory_order_relaxed);
                return 0;
            }
        }
        const Slot& s = *f->slot;
        out->sse = static_cast<const uint32_t*>([s.sse contents]) + (size_t)fb * 3 * f->num_strengths;
        out->dir = static_cast<const uint8_t*>([s.dir contents]) + (size_t)fb * 64;
        out->var = static_cast<const int32_t*>([s.var contents]) + (size_t)fb * 64;
        hits_.fetch_add(1, std::memory_order_relaxed);
        return 1;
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
        {
            std::unique_lock<std::mutex> lk(f->m);
            f->cv.wait(lk, [&] { return f->done; });  // the GPU may still be writing its buffers
        }
        recycle(std::move(f->slot));
    }

    void count_verify(int mismatch) {
        verified_.fetch_add(1, std::memory_order_relaxed);
        if (mismatch) mismatches_.fetch_add(1, std::memory_order_relaxed);
    }

    ~ExactCdef() {
        if (!enabled_) return;
        const char*    s   = std::getenv("METALAV1_STATS");
        const uint64_t ver = verified_.load();
        if ((s && std::atoi(s)) || ver) {
            const uint64_t fr = frames_submitted_.load();
            std::fprintf(stderr,
                         "[MetalAV1 exact CDEF] frames=%llu fb hits=%llu misses=%llu (gpu not ready: %llu) | gpu=%.3f ms/frame "
                         "submit=%.3f ms/frame cpu_wait=%.2f ms total (%llu waits)",
                         (unsigned long long)fr, (unsigned long long)hits_.load(), (unsigned long long)misses_.load(),
                         (unsigned long long)not_ready_.load(), fr ? gpu_us_.load() / 1000.0 / fr : 0.0, fr ? submit_us_.load() / 1000.0 / fr : 0.0,
                         wait_us_.load() / 1000.0, (unsigned long long)waits_.load());
            if (ver) {
                std::fprintf(stderr, " | verify: %llu fbs checked, %llu mismatches", (unsigned long long)ver,
                             (unsigned long long)mismatches_.load());
            }
            std::fprintf(stderr, "\n");
        }
    }

private:
    void recycle(std::unique_ptr<Slot> slot) {
        if (!slot) return;
        std::lock_guard<std::mutex> lk(mtx_);
        pool_.push_back(std::move(slot));
    }

    void init() {
        const char* g = std::getenv("METALAV1_GPU");
        if (g && std::atoi(g) == 0) return;
        // Opt-in: exact and correct, but slower end to end on M4 (see docs/ROADMAP.md, Rejected
        // Approaches): the search sits between deblocking and the reference being final, and the GPU
        // round trip is longer than SVT's parallel CPU search.
        const char* e = std::getenv("METALAV1_CDEF_EXACT");
        if (!e || std::atoi(e) == 0) return;
        const char* w = std::getenv("METALAV1_CDEF_WAIT");  // 0 = never wait: CPU search when the GPU is behind
        wait_for_gpu_ = !w || std::atoi(w) != 0;
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (device_ == nil) return;
            const std::string path = resolve_metallib();
            if (path.empty()) return;
            NSError*       err = nil;
            id<MTLLibrary> lib = [device_ newLibraryWithURL:[NSURL fileURLWithPath:@(path.c_str())] error:&err];
            if (lib == nil) return;
            id<MTLFunction> fd = [lib newFunctionWithName:@"cdef_find_dir_u8"];
            id<MTLFunction> fs = [lib newFunctionWithName:@"cdef_search_u8"];
            if (fd == nil || fs == nil) return;
            dir_pso_    = [device_ newComputePipelineStateWithFunction:fd error:&err];
            search_pso_ = [device_ newComputePipelineStateWithFunction:fs error:&err];
            if (dir_pso_ == nil || search_pso_ == nil || search_pso_.maxTotalThreadsPerThreadgroup < kSearchThreads ||
                search_pso_.threadExecutionWidth != 32)
                return;
            queue_ = [device_ newCommandQueueWithMaxCommandBufferCount:64];
            if (queue_ == nil) return;
        }
        enabled_ = true;
    }

    std::once_flag                                       init_once_;
    bool                                                 enabled_ = false;
    bool                                                 wait_for_gpu_ = true;
    id<MTLDevice>                                        device_     = nil;
    id<MTLCommandQueue>                                  queue_      = nil;
    id<MTLComputePipelineState>                          dir_pso_    = nil;
    id<MTLComputePipelineState>                          search_pso_ = nil;
    std::mutex                                           mtx_;
    std::unordered_map<uint64_t, std::shared_ptr<Frame>> frames_;
    std::vector<std::unique_ptr<Slot>>                   pool_;
    std::atomic<uint64_t> not_ready_{0}, frames_submitted_{0}, hits_{0}, misses_{0}, gpu_us_{0}, submit_us_{0}, wait_us_{0}, waits_{0},
        verified_{0}, mismatches_{0};
};

}  // namespace

extern "C" {

int metalav1_cdef_exact_enabled(void) {
    return ExactCdef::instance().enabled() ? 1 : 0;
}

int metalav1_cdef_submit(const MetalAv1CdefFrame* frame) {
    return frame ? ExactCdef::instance().submit(*frame) : 0;
}

int metalav1_cdef_fetch(uint64_t picture_number, uint32_t fb_index, MetalAv1CdefFb* out) {
    return out ? ExactCdef::instance().fetch(picture_number, fb_index, out) : 0;
}

void metalav1_cdef_release(uint64_t picture_number) {
    ExactCdef::instance().release(picture_number);
}

void metalav1_cdef_count_verify(int mismatch) {
    ExactCdef::instance().count_verify(mismatch);
}

}  // extern "C"
