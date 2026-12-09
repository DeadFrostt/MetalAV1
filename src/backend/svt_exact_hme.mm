// MetalAV1 exact GPU HME: Metal executor. The runtime (job bookkeeping, lookups, the level-1
// planner) lives in svt_exact_hme_core.cpp; this file only copies planes into a Metal arena and runs
// svt_sad_loop.metal on them.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>

#include "svt_exact_hme_core.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

namespace metalav1::hme {
namespace {

constexpr uint32_t kThreads = 64;
static_assert(METALAV1_HME_TILE_SAMPLES * 2 == 6144, "must match kTileBytes in svt_sad_loop.metal");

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

class MetalBatch final : public DeviceBatch {
public:
    id<MTLBuffer>        arena = nil;
    id<MTLBuffer>        gjobs = nil;
    id<MTLBuffer>        out   = nil;
    id<MTLCommandBuffer> cb    = nil;

    const SadLoopResultGPU* results() const override {
        return static_cast<const SadLoopResultGPU*>([out contents]);
    }
    void wait() override {
        if (cb != nil) [cb waitUntilCompleted];
    }
};

class MetalExecutor final : public Executor {
public:
    bool init() {
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (device_ == nil) return false;
            const std::string path = resolve_metallib();
            if (path.empty()) return false;
            NSError*       err = nil;
            id<MTLLibrary> lib = [device_ newLibraryWithURL:[NSURL fileURLWithPath:@(path.c_str())] error:&err];
            if (lib == nil) return false;
            id<MTLFunction> narrow = [lib newFunctionWithName:@"svt_sad_loop_u8"];
            id<MTLFunction> wide   = [lib newFunctionWithName:@"svt_sad_loop_u8_w32"];
            if (narrow == nil) return false;
            pso_narrow_ = [device_ newComputePipelineStateWithFunction:narrow error:&err];
            if (pso_narrow_ == nil || pso_narrow_.maxTotalThreadsPerThreadgroup < kThreads) return false;
            if (wide != nil) {
                // Optional: without it level-1 batches are refused (their searches run on the CPU).
                pso_wide_ = [device_ newComputePipelineStateWithFunction:wide error:&err];
                if (pso_wide_ != nil && pso_wide_.maxTotalThreadsPerThreadgroup < kThreads) pso_wide_ = nil;
            }
            queue_ = [device_ newCommandQueueWithMaxCommandBufferCount:256];
            if (queue_ == nil) return false;
        }
        return true;
    }

    std::unique_ptr<DeviceBatch> launch(const std::vector<PlaneMap>& maps, size_t arena_bytes,
                                        const std::vector<SadLoopJobGPU>& jobs, Kernel kernel, int repeat,
                                        std::function<void(bool, double)> on_done) override {
        id<MTLComputePipelineState> pso = kernel == Kernel::kWide ? pso_wide_ : pso_narrow_;
        if (pso == nil || jobs.empty()) return nullptr;
        auto b = std::make_unique<MetalBatch>();
        @autoreleasepool {
            b->arena = [device_ newBufferWithLength:arena_bytes options:MTLResourceStorageModeShared];
            b->gjobs = [device_ newBufferWithBytes:jobs.data()
                                            length:jobs.size() * sizeof(SadLoopJobGPU)
                                           options:MTLResourceStorageModeShared];
            b->out   = [device_ newBufferWithLength:jobs.size() * sizeof(SadLoopResultGPU)
                                          options:MTLResourceStorageModeShared];
            if (b->arena == nil || b->gjobs == nil || b->out == nil) return nullptr;
            uint8_t* dst = static_cast<uint8_t*>([b->arena contents]);
            for (const auto& m : maps) std::memcpy(dst + m.arena_off, m.base, m.bytes);

            const uint32_t n = (uint32_t)jobs.size();
            b->cb            = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [b->cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:b->arena offset:0 atIndex:0];
            [enc setBuffer:b->gjobs offset:0 atIndex:1];
            [enc setBuffer:b->out offset:0 atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            for (int rep = 0; rep < repeat; ++rep)
                [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
            [enc endEncoding];
            // The handler keeps the buffers alive (ARC) until the GPU finished, even if the runtime
            // dropped the batch first.
            id<MTLBuffer> keep_arena = b->arena, keep_jobs = b->gjobs, keep_out = b->out;
            __block std::function<void(bool, double)> done = std::move(on_done);
            [b->cb addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                (void)keep_arena;
                (void)keep_jobs;
                (void)keep_out;
                const bool   ok = cb.status == MTLCommandBufferStatusCompleted;
                const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                done(ok, ms);
                done = nullptr;  // drop captured shared_ptrs now, not when the block is destroyed
            }];
            [b->cb commit];
        }
        return b;
    }

private:
    id<MTLDevice>               device_     = nil;
    id<MTLCommandQueue>         queue_      = nil;
    id<MTLComputePipelineState> pso_narrow_ = nil;
    id<MTLComputePipelineState> pso_wide_   = nil;
};

}  // namespace

std::unique_ptr<Executor> make_executor() {
    auto e = std::make_unique<MetalExecutor>();
    if (!e->init()) return nullptr;
    return e;
}

}  // namespace metalav1::hme
