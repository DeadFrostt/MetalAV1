#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>

#include "metalav1/metal_backend.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace metalav1 {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct SadParamsGPU {
    uint32_t src_stride;
    uint32_t ref_stride;
    uint32_t num_pairs;
    uint32_t block_size;
};

struct MeParamsGPU {
    uint32_t width;
    uint32_t height;
    uint32_t src_stride;
    uint32_t ref_stride;
    uint32_t num_blocks;
    uint32_t block_size;
    int32_t  search_rx;
    int32_t  search_ry;
    uint32_t tile_stride;
    uint32_t use_tg_ref;
};

struct DownsampleParamsGPU {
    uint32_t src_width;
    uint32_t src_height;
    uint32_t src_stride;
    uint32_t dst_width;
    uint32_t dst_height;
    uint32_t dst_stride;
};

struct HmeFineParamsGPU {
    uint32_t width;
    uint32_t height;
    uint32_t src_stride;
    uint32_t ref_stride;
    uint32_t blocks_x;
    uint32_t blocks_y;
    uint32_t block_size;
    int32_t  fine_rx;
    int32_t  fine_ry;
    uint32_t tile_stride;
    uint32_t use_tg_ref;
};

struct InvTxfmParamsGPU {
    uint32_t tx_size;
    uint32_t num_blocks;
    uint32_t pred_stride;
    uint32_t dst_stride;
    uint32_t bd;
    uint32_t blocks_per_tg;
    uint32_t threads_per_block;
    uint32_t pad;
};

struct TgLayout {
    uint32_t tile_stride = 0;
    uint32_t use_tg_ref  = 0;
    size_t   tg_bytes    = 0;
    uint32_t tg_threads  = 128;
};

// Computes exact dynamic threadgroup memory layout (keeping headroom under 32 KiB limit).
TgLayout compute_me_tg_layout(uint32_t B, int32_t rx, int32_t ry, size_t elem_size,
                              size_t max_tg_bytes, size_t reserved_static_bytes = 256) {
    TgLayout l{};
    const uint32_t max_sw      = static_cast<uint32_t>(2 * rx + 1);
    const uint32_t max_sh      = static_cast<uint32_t>(2 * ry + 1);
    const uint32_t max_tile_w  = (max_sw - 1u) + B;
    const uint32_t max_tile_h  = (max_sh - 1u) + B;
    // Pad by >= 4 elements and align to 4 so sliding uchar4/ushort4 loads never read past tile_stride.
    const uint32_t tile_stride = ((max_tile_w + 4u) + 3u) & ~3u;

    const size_t src_bytes = static_cast<size_t>(B) * B * elem_size;
    const size_t ref_bytes = static_cast<size_t>(tile_stride) * max_tile_h * elem_size;
    const size_t budget    = (max_tg_bytes > reserved_static_bytes) ? (max_tg_bytes - reserved_static_bytes) : 16384;

    if (src_bytes + ref_bytes <= budget) {
        l.tile_stride = tile_stride;
        l.use_tg_ref  = 1;
        l.tg_bytes    = ((src_bytes + ref_bytes) + 15u) & ~size_t(15u);
    } else {
        l.tile_stride = 0;
        l.use_tg_ref  = 0;
        l.tg_bytes    = (src_bytes + 15u) & ~size_t(15u);
    }

    // Choose threadgroup width matched to 4-candidate horizontal group count (multiple of 32).
    const uint32_t groups_x   = (max_sw + 3u) >> 2;
    const uint32_t num_groups = groups_x * max_sh;
    if (num_groups <= 32) {
        l.tg_threads = 32;
    } else if (num_groups <= 96) {
        l.tg_threads = 64;
    } else {
        l.tg_threads = 128;
    }
    return l;
}

std::string resolve_metallib_path(const std::string& explicit_path) {
    namespace fs = std::filesystem;
    if (!explicit_path.empty() && fs::exists(explicit_path)) {
        return explicit_path;
    }

    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    if (size > 0) {
        std::string exe_buf(size, '\0');
        if (_NSGetExecutablePath(exe_buf.data(), &size) == 0) {
            fs::path exe_dir = fs::path(exe_buf.c_str()).parent_path();
            fs::path sibling = exe_dir / "metalav1_kernels.metallib";
            if (fs::exists(sibling)) {
                return sibling.string();
            }
        }
    }

#ifdef METALAV1_DEFAULT_METALLIB_PATH
    if (fs::exists(METALAV1_DEFAULT_METALLIB_PATH)) {
        return METALAV1_DEFAULT_METALLIB_PATH;
    }
#endif

    if (fs::exists("metalav1_kernels.metallib")) {
        return "metalav1_kernels.metallib";
    }
    return {};
}

const char* sad_kernel_name(bool is_u16, BlockSize bs) {
    if (!is_u16) {
        switch (bs) {
            case BlockSize::B8x8:   return "batch_sad_u8_8x8";
            case BlockSize::B16x16: return "batch_sad_u8_16x16";
            case BlockSize::B32x32: return "batch_sad_u8_32x32";
            case BlockSize::B64x64: return "batch_sad_u8_64x64";
        }
    } else {
        switch (bs) {
            case BlockSize::B8x8:   return "batch_sad_u16_8x8";
            case BlockSize::B16x16: return "batch_sad_u16_16x16";
            case BlockSize::B32x32: return "batch_sad_u16_32x32";
            case BlockSize::B64x64: return "batch_sad_u16_64x64";
        }
    }
    return nullptr;
}

}  // namespace

struct MetalBackend::Impl {
    id<MTLDevice>                                         device  = nil;
    id<MTLLibrary>                                        library = nil;
    std::unique_ptr<MemoryManager>                        memory;
    std::unique_ptr<CommandQueue>                         queue;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
    size_t                                                max_tg_mem = 32768;
    bool                                                  initialized = false;

    id<MTLComputePipelineState> get_pipeline(const char* name) const {
        auto it = pipelines.find(name);
        return (it != pipelines.end()) ? it->second : nil;
    }

    // Lazily-built pipelines specialized with uint function constant 0 (e.g. per AV1 TxSize).
    uint32_t recon_tg_threads = [] {
        const char* e = std::getenv("METALAV1_RECON_TG");  // tuning knob (threads per threadgroup)
        const int v = e ? std::atoi(e) : 0;
        return static_cast<uint32_t>(v >= 32 && v <= 1024 ? v : 128);
    }();
    std::mutex                                             spec_mutex;
    std::unordered_map<std::string, id<MTLComputePipelineState>> spec_pipelines;

    id<MTLComputePipelineState> get_specialized(const char* name, uint32_t fc0) {
        const std::string key = std::string(name) + "#" + std::to_string(fc0);
        std::lock_guard<std::mutex> lock(spec_mutex);
        auto it = spec_pipelines.find(key);
        if (it != spec_pipelines.end()) return it->second;
        @autoreleasepool {
            MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
            [fcv setConstantValue:&fc0 type:MTLDataTypeUInt atIndex:0];
            NSError* err = nil;
            id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]
                                               constantValues:fcv
                                                        error:&err];
            if (fn == nil) {
                std::fprintf(stderr, "[MetalAV1] Failed to specialize %s: %s\n", key.c_str(),
                             err ? [[err localizedDescription] UTF8String] : "unknown");
                return nil;
            }
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
            if (pso == nil) {
                std::fprintf(stderr, "[MetalAV1] Failed to build PSO %s: %s\n", key.c_str(),
                             err ? [[err localizedDescription] UTF8String] : "unknown");
                return nil;
            }
            spec_pipelines.emplace(key, pso);
            return pso;
        }
    }

    bool load_pipeline(const char* name) {
        @autoreleasepool {
            NSString* fn_name = [NSString stringWithUTF8String:name];
            id<MTLFunction> fn = [library newFunctionWithName:fn_name];
            if (fn == nil) {
                std::fprintf(stderr, "[MetalAV1] Missing Metal kernel function: %s\n", name);
                return false;
            }
            NSError* err = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
            if (pso == nil || err != nil) {
                std::fprintf(stderr, "[MetalAV1] Failed to build PSO for %s: %s\n",
                             name, err ? [[err localizedDescription] UTF8String] : "unknown");
                return false;
            }
            pipelines.emplace(name, pso);
            return true;
        }
    }
};

MetalBackend::MetalBackend() : impl_(std::make_unique<Impl>()) {}
MetalBackend::~MetalBackend() = default;

bool MetalBackend::initialize(const std::string& metallib_path, uint32_t max_in_flight) {
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (impl_->device == nil) {
            std::fprintf(stderr, "[MetalAV1] No Metal-compatible GPU device available.\n");
            return false;
        }

        impl_->max_tg_mem = static_cast<size_t>([impl_->device maxThreadgroupMemoryLength]);

        std::string lib_path = resolve_metallib_path(metallib_path);
        if (lib_path.empty()) {
            std::fprintf(stderr, "[MetalAV1] Could not locate metalav1_kernels.metallib.\n");
            return false;
        }

        NSURL* url   = [NSURL fileURLWithPath:[NSString stringWithUTF8String:lib_path.c_str()]];
        NSError* err = nil;
        impl_->library = [impl_->device newLibraryWithURL:url error:&err];
        if (impl_->library == nil) {
            std::fprintf(stderr, "[MetalAV1] Failed to load metallib '%s': %s\n",
                         lib_path.c_str(), err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        const char* kernel_names[] = {
            "batch_sad_u8_8x8",
            "batch_sad_u8_16x16",
            "batch_sad_u8_32x32",
            "batch_sad_u8_64x64",
            "batch_sad_u16_8x8",
            "batch_sad_u16_16x16",
            "batch_sad_u16_32x32",
            "batch_sad_u16_64x64",
            "batch_ssd_u8",
            "batch_ssd_u16",
            "me_full_search_u8",
            "me_full_search_u16",
            "me_sb64_multip_u8",
            "downsample_2x2_box_u8",
            "hme_fine_refine_u8",
            "av1_intra_edge_prep",
            // av1_inv_txfm_add_*, av1_intra_nondir_*, av1_intra_dr_* are specialized per TxSize on
            // first use (get_specialized).
        };

        for (const char* name : kernel_names) {
            if (!impl_->load_pipeline(name)) {
                return false;
            }
        }

        void* dev_ptr = (__bridge void*)impl_->device;
        impl_->memory = std::make_unique<MemoryManager>(dev_ptr);
        impl_->queue  = std::make_unique<CommandQueue>(dev_ptr, max_in_flight);
        impl_->initialized = true;
        return true;
    }
}

bool MetalBackend::is_initialized() const noexcept {
    return impl_->initialized;
}

DeviceInfo MetalBackend::device_info() const {
    DeviceInfo info{};
    if (!impl_->initialized) return info;

    @autoreleasepool {
        info.name                        = [[impl_->device name] UTF8String];
        info.max_threads_per_threadgroup = static_cast<uint32_t>([impl_->device maxThreadsPerThreadgroup].width);
        info.recommended_working_set     = static_cast<uint64_t>([impl_->device recommendedMaxWorkingSetSize]);
        info.threadgroup_memory_bytes    = static_cast<uint64_t>([impl_->device maxThreadgroupMemoryLength]);
        info.has_unified_memory          = [impl_->device hasUnifiedMemory] ? true : false;
        auto pso                         = impl_->get_pipeline("me_full_search_u8");
        info.simd_width                  = pso ? static_cast<uint32_t>([pso threadExecutionWidth]) : 32u;
    }
    return info;
}

MemoryManager& MetalBackend::memory_manager() { return *impl_->memory; }
CommandQueue&  MetalBackend::command_queue()  { return *impl_->queue; }

bool MetalBackend::dispatch_sad_u8(const BufferHandle& src_buf, uint32_t src_stride,
                                   const BufferHandle& ref_buf, uint32_t ref_stride,
                                   const BufferHandle& pairs_buf, uint32_t num_pairs,
                                   BlockSize block_size, BufferHandle& out_sad_buf,
                                   DispatchMetrics* metrics) {
    if (!impl_->initialized || num_pairs == 0) return false;
    const char* kname = sad_kernel_name(false, block_size);
    id<MTLComputePipelineState> pso = impl_->get_pipeline(kname);
    if (pso == nil) return false;

    const auto t0 = Clock::now();
    void* cb_handle = impl_->queue->begin_command_buffer();
    if (!cb_handle) return false;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)src_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ref_buf.native_handle() offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)pairs_buf.native_handle() offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_sad_buf.native_handle() offset:0 atIndex:3];

        SadParamsGPU params{src_stride, ref_stride, num_pairs, static_cast<uint32_t>(block_size)};
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        if (block_size == BlockSize::B64x64) {
            [enc dispatchThreadgroups:MTLSizeMake(num_pairs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            const uint32_t threads_per_pair = static_cast<uint32_t>(block_size);
            const uint32_t total_threads    = num_pairs * threads_per_pair;
            const uint32_t tg_size          = 256;
            const uint32_t num_tgs          = (total_threads + tg_size - 1) / tg_size;
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        }
        [enc endEncoding];
    }

    const auto t_enc = Clock::now();
    double gpu_ms = impl_->queue->commit_and_wait(cb_handle);
    const auto t1 = Clock::now();

    if (metrics) {
        const uint64_t b = static_cast<uint64_t>(block_size);
        metrics->encode_ms     = elapsed_ms(t0, t_enc);
        metrics->wall_ms       = elapsed_ms(t0, t1);
        metrics->gpu_kernel_ms = gpu_ms;
        metrics->pixel_ops     = static_cast<uint64_t>(num_pairs) * b * b;
    }
    return true;
}

bool MetalBackend::dispatch_sad_u16(const BufferHandle& src_buf, uint32_t src_stride,
                                    const BufferHandle& ref_buf, uint32_t ref_stride,
                                    const BufferHandle& pairs_buf, uint32_t num_pairs,
                                    BlockSize block_size, BufferHandle& out_sad_buf,
                                    DispatchMetrics* metrics) {
    if (!impl_->initialized || num_pairs == 0) return false;
    const char* kname = sad_kernel_name(true, block_size);
    id<MTLComputePipelineState> pso = impl_->get_pipeline(kname);
    if (pso == nil) return false;

    const auto t0 = Clock::now();
    void* cb_handle = impl_->queue->begin_command_buffer();
    if (!cb_handle) return false;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)src_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ref_buf.native_handle() offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)pairs_buf.native_handle() offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_sad_buf.native_handle() offset:0 atIndex:3];

        SadParamsGPU params{src_stride, ref_stride, num_pairs, static_cast<uint32_t>(block_size)};
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        if (block_size == BlockSize::B64x64) {
            [enc dispatchThreadgroups:MTLSizeMake(num_pairs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            const uint32_t threads_per_pair = static_cast<uint32_t>(block_size);
            const uint32_t total_threads    = num_pairs * threads_per_pair;
            const uint32_t tg_size          = 256;
            const uint32_t num_tgs          = (total_threads + tg_size - 1) / tg_size;
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        }
        [enc endEncoding];
    }

    const auto t_enc = Clock::now();
    double gpu_ms = impl_->queue->commit_and_wait(cb_handle);
    const auto t1 = Clock::now();

    if (metrics) {
        const uint64_t b = static_cast<uint64_t>(block_size);
        metrics->encode_ms     = elapsed_ms(t0, t_enc);
        metrics->wall_ms       = elapsed_ms(t0, t1);
        metrics->gpu_kernel_ms = gpu_ms;
        metrics->pixel_ops     = static_cast<uint64_t>(num_pairs) * b * b;
    }
    return true;
}

bool MetalBackend::dispatch_ssd_u8(const BufferHandle& src_buf, uint32_t src_stride,
                                   const BufferHandle& ref_buf, uint32_t ref_stride,
                                   const BufferHandle& pairs_buf, uint32_t num_pairs,
                                   BlockSize block_size, BufferHandle& out_ssd_buf,
                                   DispatchMetrics* metrics) {
    if (!impl_->initialized || num_pairs == 0) return false;
    id<MTLComputePipelineState> pso = impl_->get_pipeline("batch_ssd_u8");
    if (pso == nil) return false;

    const auto t0 = Clock::now();
    void* cb_handle = impl_->queue->begin_command_buffer();
    if (!cb_handle) return false;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)src_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ref_buf.native_handle() offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)pairs_buf.native_handle() offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_ssd_buf.native_handle() offset:0 atIndex:3];

        SadParamsGPU params{src_stride, ref_stride, num_pairs, static_cast<uint32_t>(block_size)};
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        const uint32_t tg_size = (static_cast<uint32_t>(block_size) <= 32u) ? 32u : 64u;
        [enc dispatchThreadgroups:MTLSizeMake(num_pairs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        [enc endEncoding];
    }

    const auto t_enc = Clock::now();
    double gpu_ms = impl_->queue->commit_and_wait(cb_handle);
    const auto t1 = Clock::now();

    if (metrics) {
        const uint64_t b = static_cast<uint64_t>(block_size);
        metrics->encode_ms     = elapsed_ms(t0, t_enc);
        metrics->wall_ms       = elapsed_ms(t0, t1);
        metrics->gpu_kernel_ms = gpu_ms;
        metrics->pixel_ops     = static_cast<uint64_t>(num_pairs) * b * b;
    }
    return true;
}

bool MetalBackend::dispatch_ssd_u16(const BufferHandle& src_buf, uint32_t src_stride,
                                    const BufferHandle& ref_buf, uint32_t ref_stride,
                                    const BufferHandle& pairs_buf, uint32_t num_pairs,
                                    BlockSize block_size, BufferHandle& out_ssd_buf,
                                    DispatchMetrics* metrics) {
    if (!impl_->initialized || num_pairs == 0) return false;
    id<MTLComputePipelineState> pso = impl_->get_pipeline("batch_ssd_u16");
    if (pso == nil) return false;

    const auto t0 = Clock::now();
    void* cb_handle = impl_->queue->begin_command_buffer();
    if (!cb_handle) return false;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)src_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ref_buf.native_handle() offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)pairs_buf.native_handle() offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_ssd_buf.native_handle() offset:0 atIndex:3];

        SadParamsGPU params{src_stride, ref_stride, num_pairs, static_cast<uint32_t>(block_size)};
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        const uint32_t tg_size = (static_cast<uint32_t>(block_size) <= 32u) ? 32u : 64u;
        [enc dispatchThreadgroups:MTLSizeMake(num_pairs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        [enc endEncoding];
    }

    const auto t_enc = Clock::now();
    double gpu_ms = impl_->queue->commit_and_wait(cb_handle);
    const auto t1 = Clock::now();

    if (metrics) {
        const uint64_t b = static_cast<uint64_t>(block_size);
        metrics->encode_ms     = elapsed_ms(t0, t_enc);
        metrics->wall_ms       = elapsed_ms(t0, t1);
        metrics->gpu_kernel_ms = gpu_ms;
        metrics->pixel_ops     = static_cast<uint64_t>(num_pairs) * b * b;
    }
    return true;
}

bool MetalBackend::dispatch_me_u8(const BufferHandle& src_buf, uint32_t width, uint32_t height, uint32_t src_stride,
                                  const BufferHandle& ref_buf, uint32_t ref_stride,
                                  const BufferHandle& blocks_buf, uint32_t num_blocks,
                                  BlockSize block_size, int32_t search_rx, int32_t search_ry,
                                  BufferHandle& out_mvs_buf, DispatchMetrics* metrics) {
    if (!impl_->initialized || num_blocks == 0) return false;
    id<MTLComputePipelineState> pso = impl_->get_pipeline("me_full_search_u8");
    if (pso == nil) return false;

    const uint32_t B = static_cast<uint32_t>(block_size);
    const TgLayout tg = compute_me_tg_layout(B, search_rx, search_ry, sizeof(uint16_t), impl_->max_tg_mem, 256);

    const auto t0 = Clock::now();
    void* cb_handle = impl_->queue->begin_command_buffer();
    if (!cb_handle) return false;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)src_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ref_buf.native_handle() offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)blocks_buf.native_handle() offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_mvs_buf.native_handle() offset:0 atIndex:3];

        MeParamsGPU params{width, height, src_stride, ref_stride, num_blocks, B,
                           search_rx, search_ry, tg.tile_stride, tg.use_tg_ref};
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc setThreadgroupMemoryLength:tg.tg_bytes atIndex:0];

        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg.tg_threads, 1, 1)];
        [enc endEncoding];
    }

    const auto t_enc = Clock::now();
    double gpu_ms = impl_->queue->commit_and_wait(cb_handle);
    const auto t1 = Clock::now();

    if (metrics) {
        const uint64_t b     = static_cast<uint64_t>(block_size);
        const uint64_t cands = static_cast<uint64_t>(2 * search_rx + 1) * static_cast<uint64_t>(2 * search_ry + 1);
        metrics->encode_ms     = elapsed_ms(t0, t_enc);
        metrics->wall_ms       = elapsed_ms(t0, t1);
        metrics->gpu_kernel_ms = gpu_ms;
        metrics->pixel_ops     = static_cast<uint64_t>(num_blocks) * cands * b * b;
    }
    return true;
}

SubmissionHandle MetalBackend::dispatch_me_u8_async(
    const BufferHandle& src_buf, uint32_t width, uint32_t height, uint32_t src_stride,
    const BufferHandle& ref_buf, uint32_t ref_stride,
    const BufferHandle& blocks_buf, uint32_t num_blocks,
    BlockSize block_size, int32_t search_rx, int32_t search_ry,
    BufferHandle& out_mvs_buf) {
    if (!impl_->initialized || num_blocks == 0) return {};
    id<MTLComputePipelineState> pso = impl_->get_pipeline("me_full_search_u8");
    if (pso == nil) return {};

    const uint32_t B  = static_cast<uint32_t>(block_size);
    const TgLayout tg = compute_me_tg_layout(B, search_rx, search_ry, sizeof(uint16_t), impl_->max_tg_mem, 256);

    void* cb_handle = impl_->queue->begin_command_buffer();
    if (!cb_handle) return {};

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)src_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ref_buf.native_handle() offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)blocks_buf.native_handle() offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_mvs_buf.native_handle() offset:0 atIndex:3];

        MeParamsGPU params{width, height, src_stride, ref_stride, num_blocks, B,
                           search_rx, search_ry, tg.tile_stride, tg.use_tg_ref};
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc setThreadgroupMemoryLength:tg.tg_bytes atIndex:0];

        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg.tg_threads, 1, 1)];
        [enc endEncoding];
    }

    return impl_->queue->commit_async(cb_handle);
}

bool MetalBackend::dispatch_me_u16(const BufferHandle& src_buf, uint32_t width, uint32_t height, uint32_t src_stride,
                                   const BufferHandle& ref_buf, uint32_t ref_stride,
                                   const BufferHandle& blocks_buf, uint32_t num_blocks,
                                   BlockSize block_size, int32_t search_rx, int32_t search_ry,
                                   BufferHandle& out_mvs_buf, DispatchMetrics* metrics) {
    if (!impl_->initialized || num_blocks == 0) return false;
    id<MTLComputePipelineState> pso = impl_->get_pipeline("me_full_search_u16");
    if (pso == nil) return false;

    const uint32_t B  = static_cast<uint32_t>(block_size);
    const TgLayout tg = compute_me_tg_layout(B, search_rx, search_ry, sizeof(uint16_t), impl_->max_tg_mem, 256);

    const auto t0 = Clock::now();
    void* cb_handle = impl_->queue->begin_command_buffer();
    if (!cb_handle) return false;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)src_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ref_buf.native_handle() offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)blocks_buf.native_handle() offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_mvs_buf.native_handle() offset:0 atIndex:3];

        MeParamsGPU params{width, height, src_stride, ref_stride, num_blocks, B,
                           search_rx, search_ry, tg.tile_stride, tg.use_tg_ref};
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc setThreadgroupMemoryLength:tg.tg_bytes atIndex:0];

        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg.tg_threads, 1, 1)];
        [enc endEncoding];
    }

    const auto t_enc = Clock::now();
    double gpu_ms = impl_->queue->commit_and_wait(cb_handle);
    const auto t1 = Clock::now();

    if (metrics) {
        const uint64_t b     = static_cast<uint64_t>(block_size);
        const uint64_t cands = static_cast<uint64_t>(2 * search_rx + 1) * static_cast<uint64_t>(2 * search_ry + 1);
        metrics->encode_ms     = elapsed_ms(t0, t_enc);
        metrics->wall_ms       = elapsed_ms(t0, t1);
        metrics->gpu_kernel_ms = gpu_ms;
        metrics->pixel_ops     = static_cast<uint64_t>(num_blocks) * cands * b * b;
    }
    return true;
}

bool MetalBackend::dispatch_me_sb64_multip_u8(const BufferHandle& src_buf, uint32_t width, uint32_t height,
                                              uint32_t src_stride, const BufferHandle& ref_buf, uint32_t ref_stride,
                                              const BufferHandle& sb_blocks_buf, uint32_t num_sbs,
                                              int32_t search_rx, int32_t search_ry,
                                              BufferHandle& out_multip_buf, DispatchMetrics* metrics) {
    if (!impl_->initialized || num_sbs == 0) return false;
    id<MTLComputePipelineState> pso = impl_->get_pipeline("me_sb64_multip_u8");
    if (pso == nil) return false;

    // Reserve ~3.5 KiB for static tg_half64 + tg_best_sad + tg_best_idx
    const TgLayout tg = compute_me_tg_layout(64u, search_rx, search_ry, sizeof(uint16_t), impl_->max_tg_mem, 3200);

    const auto t0 = Clock::now();
    void* cb_handle = impl_->queue->begin_command_buffer();
    if (!cb_handle) return false;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)src_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ref_buf.native_handle() offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)sb_blocks_buf.native_handle() offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_multip_buf.native_handle() offset:0 atIndex:3];

        MeParamsGPU params{width, height, src_stride, ref_stride, num_sbs, 64u,
                           search_rx, search_ry, tg.tile_stride, tg.use_tg_ref};
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc setThreadgroupMemoryLength:tg.tg_bytes atIndex:0];

        [enc dispatchThreadgroups:MTLSizeMake(num_sbs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    const auto t_enc = Clock::now();
    double gpu_ms = impl_->queue->commit_and_wait(cb_handle);
    const auto t1 = Clock::now();

    if (metrics) {
        const uint64_t cands = static_cast<uint64_t>(2 * search_rx + 1) * static_cast<uint64_t>(2 * search_ry + 1);
        metrics->encode_ms     = elapsed_ms(t0, t_enc);
        metrics->wall_ms       = elapsed_ms(t0, t1);
        metrics->gpu_kernel_ms = gpu_ms;
        metrics->pixel_ops     = static_cast<uint64_t>(num_sbs) * cands * 64ull * 64ull;
    }
    return true;
}

bool MetalBackend::dispatch_hme_u8(const BufferHandle& src_buf, uint32_t width, uint32_t height, uint32_t src_stride,
                                   const BufferHandle& ref_buf, uint32_t ref_stride,
                                   BlockSize block_size, int32_t coarse_rx, int32_t coarse_ry,
                                   int32_t fine_rx, int32_t fine_ry,
                                   BufferHandle& out_mvs_buf, DispatchMetrics* metrics) {
    const uint32_t B = static_cast<uint32_t>(block_size);
    if (!impl_->initialized || B < 16u || width < B || height < B) return false;

    const uint32_t blocks_x   = width / B;
    const uint32_t blocks_y   = height / B;
    const uint32_t num_blocks = blocks_x * blocks_y;
    if (num_blocks == 0) return false;

    const uint32_t half_w      = width / 2;
    const uint32_t half_h      = height / 2;
    const uint32_t half_stride = (half_w + 63u) & ~63u;
    const uint32_t half_B      = B / 2;

    BufferHandle src_half      = impl_->memory->acquire(static_cast<size_t>(half_stride) * half_h, StorageMode::Private);
    BufferHandle ref_half      = impl_->memory->acquire(static_cast<size_t>(half_stride) * half_h, StorageMode::Private);
    BufferHandle coarse_blocks = impl_->memory->acquire(num_blocks * sizeof(SearchBlockDesc), StorageMode::Shared);
    BufferHandle coarse_mvs    = impl_->memory->acquire(num_blocks * sizeof(MotionVectorResult), StorageMode::Private);

    auto* cblk = coarse_blocks.as<SearchBlockDesc>();
    for (uint32_t by = 0; by < blocks_y; ++by) {
        for (uint32_t bx = 0; bx < blocks_x; ++bx) {
            cblk[by * blocks_x + bx] = SearchBlockDesc{bx * half_B, by * half_B, 0, 0, 0};
        }
    }

    id<MTLComputePipelineState> pso_ds   = impl_->get_pipeline("downsample_2x2_box_u8");
    id<MTLComputePipelineState> pso_me   = impl_->get_pipeline("me_full_search_u8");
    id<MTLComputePipelineState> pso_fine = impl_->get_pipeline("hme_fine_refine_u8");
    if (!pso_ds || !pso_me || !pso_fine) return false;

    const TgLayout tg_coarse = compute_me_tg_layout(half_B, coarse_rx, coarse_ry, sizeof(uint16_t), impl_->max_tg_mem, 256);
    const TgLayout tg_fine   = compute_me_tg_layout(B, fine_rx, fine_ry, sizeof(uint16_t), impl_->max_tg_mem, 256);

    const auto t0 = Clock::now();
    void* cb_handle = impl_->queue->begin_command_buffer();
    if (!cb_handle) return false;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        const MTLSize ds_tg   = MTLSizeMake(16, 16, 1);
        const MTLSize ds_grid = MTLSizeMake((half_w + 15) / 16, (half_h + 15) / 16, 1);

        [enc setComputePipelineState:pso_ds];
        DownsampleParamsGPU ds_src{width, height, src_stride, half_w, half_h, half_stride};
        [enc setBuffer:(__bridge id<MTLBuffer>)src_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)src_half.native_handle() offset:0 atIndex:1];
        [enc setBytes:&ds_src length:sizeof(ds_src) atIndex:2];
        [enc dispatchThreadgroups:ds_grid threadsPerThreadgroup:ds_tg];

        DownsampleParamsGPU ds_ref{width, height, ref_stride, half_w, half_h, half_stride};
        [enc setBuffer:(__bridge id<MTLBuffer>)ref_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ref_half.native_handle() offset:0 atIndex:1];
        [enc setBytes:&ds_ref length:sizeof(ds_ref) atIndex:2];
        [enc dispatchThreadgroups:ds_grid threadsPerThreadgroup:ds_tg];

        [enc setComputePipelineState:pso_me];
        [enc setBuffer:(__bridge id<MTLBuffer>)src_half.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ref_half.native_handle() offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)coarse_blocks.native_handle() offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)coarse_mvs.native_handle() offset:0 atIndex:3];
        MeParamsGPU coarse_params{half_w, half_h, half_stride, half_stride, num_blocks, half_B,
                                  coarse_rx, coarse_ry, tg_coarse.tile_stride, tg_coarse.use_tg_ref};
        [enc setBytes:&coarse_params length:sizeof(coarse_params) atIndex:4];
        [enc setThreadgroupMemoryLength:tg_coarse.tg_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_coarse.tg_threads, 1, 1)];

        [enc setComputePipelineState:pso_fine];
        [enc setBuffer:(__bridge id<MTLBuffer>)src_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ref_buf.native_handle() offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)coarse_mvs.native_handle() offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_mvs_buf.native_handle() offset:0 atIndex:3];
        HmeFineParamsGPU fine_params{width, height, src_stride, ref_stride, blocks_x, blocks_y, B,
                                     fine_rx, fine_ry, tg_fine.tile_stride, tg_fine.use_tg_ref};
        [enc setBytes:&fine_params length:sizeof(fine_params) atIndex:4];
        [enc setThreadgroupMemoryLength:tg_fine.tg_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_fine.tg_threads, 1, 1)];

        [enc endEncoding];
    }

    const auto t_enc = Clock::now();
    double gpu_ms = impl_->queue->commit_and_wait(cb_handle);
    const auto t1 = Clock::now();

    if (metrics) {
        const uint64_t coarse_ops = static_cast<uint64_t>(num_blocks) *
                                    static_cast<uint64_t>(2 * coarse_rx + 1) *
                                    static_cast<uint64_t>(2 * coarse_ry + 1) * half_B * half_B;
        const uint64_t fine_ops   = static_cast<uint64_t>(num_blocks) *
                                    static_cast<uint64_t>(2 * fine_rx + 1) *
                                    static_cast<uint64_t>(2 * fine_ry + 1) * B * B;
        metrics->encode_ms     = elapsed_ms(t0, t_enc);
        metrics->wall_ms       = elapsed_ms(t0, t1);
        metrics->gpu_kernel_ms = gpu_ms;
        metrics->pixel_ops     = coarse_ops + fine_ops;
    }
    return true;
}

bool MetalBackend::dispatch_inv_txfm_add(const InvTxfmBatch* batches, uint32_t num_batches, uint32_t bit_depth,
                                         const BufferHandle& coeffs_buf, const BufferHandle& descs_buf,
                                         const BufferHandle& pred_buf, uint32_t pred_stride,
                                         BufferHandle& dst_buf, uint32_t dst_stride,
                                         DispatchMetrics* metrics) {
    if (!impl_->initialized || batches == nullptr || num_batches == 0) return false;
    // 32-bit butterflies in av1_inv_txfm_1d.h are proven exact only for bd <= 10.
    if (bit_depth != 8 && bit_depth != 10) return false;
    const char* kname = bit_depth == 8 ? "av1_inv_txfm_add_u8" : "av1_inv_txfm_add_u16";
    for (uint32_t b = 0; b < num_batches; ++b) {
        if (batches[b].num_blocks && batches[b].tx_size < static_cast<uint32_t>(Av1TxSize::COUNT) &&
            impl_->get_specialized(kname, batches[b].tx_size) == nil)
            return false;
    }

    const auto t0 = Clock::now();
    void* cb_handle = impl_->queue->begin_command_buffer();
    if (!cb_handle) return false;

    uint64_t pixels = 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setBuffer:(__bridge id<MTLBuffer>)coeffs_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)pred_buf.native_handle() offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)dst_buf.native_handle() offset:0 atIndex:3];

        for (uint32_t b = 0; b < num_batches; ++b) {
            const InvTxfmBatch& bt = batches[b];
            if (bt.num_blocks == 0 || bt.tx_size >= static_cast<uint32_t>(Av1TxSize::COUNT)) continue;
            id<MTLComputePipelineState> pso = impl_->get_specialized(kname, bt.tx_size);
            [enc setComputePipelineState:pso];
            const uint32_t max_tg = static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
            const uint32_t w = kAv1TxW[bt.tx_size];
            const uint32_t h = kAv1TxH[bt.tx_size];
            const uint32_t T = std::max(w, h);
            const uint32_t tg_target = impl_->recon_tg_threads;
            uint32_t bpt = std::max<uint32_t>(1u, std::min<uint32_t>(tg_target, max_tg) / T);
            // Keep threadgroup memory (bpt * (w + 1) * h int32, padded rows) within the device limit.
            while (bpt > 1 && static_cast<size_t>(bpt) * (w + 1) * h * 4u > impl_->max_tg_mem) --bpt;

            InvTxfmParamsGPU params{bt.tx_size, bt.num_blocks, pred_stride, dst_stride, bit_depth, bpt, T, 0};
            [enc setBuffer:(__bridge id<MTLBuffer>)descs_buf.native_handle()
                    offset:static_cast<NSUInteger>(bt.first_desc) * sizeof(InvTxfmBlockDesc)
                   atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setThreadgroupMemoryLength:((static_cast<size_t>(bpt) * (w + 1) * h * 4u) + 15u) & ~size_t(15u)
                                     atIndex:0];
            const uint32_t num_tgs = (bt.num_blocks + bpt - 1) / bpt;
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(bpt) * T, 1, 1)];
            pixels += static_cast<uint64_t>(bt.num_blocks) * w * h;
        }
        [enc endEncoding];
    }

    const auto t_enc = Clock::now();
    double gpu_ms = impl_->queue->commit_and_wait(cb_handle);
    const auto t1 = Clock::now();
    if (gpu_ms < 0.0) return false;
    if (metrics) {
        metrics->encode_ms     = elapsed_ms(t0, t_enc);
        metrics->wall_ms       = elapsed_ms(t0, t1);
        metrics->gpu_kernel_ms = gpu_ms;
        metrics->pixel_ops     = pixels;
    }
    return true;
}

struct IntraParamsGPU {
    uint32_t tx_size;
    uint32_t num_blocks;
    uint32_t dst_stride;
    uint32_t bd;
};

bool MetalBackend::dispatch_intra_pred(const InvTxfmBatch* batches, uint32_t num_batches, uint32_t bit_depth,
                                       const BufferHandle& edges_buf, const BufferHandle& descs_buf,
                                       BufferHandle& dst_buf, uint32_t dst_stride, DispatchMetrics* metrics) {
    return dispatch_intra_common(bit_depth == 8 ? "av1_intra_nondir_u8" : "av1_intra_nondir_u16", batches,
                                 num_batches, bit_depth, edges_buf, descs_buf, dst_buf, dst_stride, metrics);
}

bool MetalBackend::dispatch_intra_dr(const InvTxfmBatch* batches, uint32_t num_batches, uint32_t bit_depth,
                                     const BufferHandle& edges_buf, const BufferHandle& descs_buf,
                                     BufferHandle& dst_buf, uint32_t dst_stride, DispatchMetrics* metrics) {
    return dispatch_intra_common(bit_depth == 8 ? "av1_intra_dr_u8" : "av1_intra_dr_u16", batches, num_batches,
                                 bit_depth, edges_buf, descs_buf, dst_buf, dst_stride, metrics);
}

bool MetalBackend::dispatch_intra_edge_prep(uint32_t num_blocks, uint32_t bit_depth, BufferHandle& edges_buf,
                                            const BufferHandle& ops_buf, DispatchMetrics* metrics) {
    if (!impl_->initialized || num_blocks == 0) return false;
    if (bit_depth != 8 && bit_depth != 10 && bit_depth != 12) return false;
    id<MTLComputePipelineState> pso = impl_->get_pipeline("av1_intra_edge_prep");
    if (pso == nil) return false;
    const auto t0 = Clock::now();
    void* cb_handle = impl_->queue->begin_command_buffer();
    if (!cb_handle) return false;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)edges_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ops_buf.native_handle() offset:0 atIndex:1];
        const uint32_t params[2] = {num_blocks, bit_depth};
        [enc setBytes:params length:sizeof(params) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(num_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
    }
    const auto t_enc = Clock::now();
    const double gpu_ms = impl_->queue->commit_and_wait(cb_handle);
    if (metrics) {
        metrics->encode_ms     = elapsed_ms(t0, t_enc);
        metrics->wall_ms       = elapsed_ms(t0, Clock::now());
        metrics->gpu_kernel_ms = gpu_ms;
        metrics->pixel_ops     = num_blocks;
    }
    return true;
}

bool MetalBackend::dispatch_intra_common(const char* kname, const InvTxfmBatch* batches, uint32_t num_batches,
                                         uint32_t bit_depth, const BufferHandle& edges_buf,
                                         const BufferHandle& descs_buf, BufferHandle& dst_buf, uint32_t dst_stride,
                                         DispatchMetrics* metrics) {
    if (!impl_->initialized || batches == nullptr || num_batches == 0) return false;
    if (bit_depth != 8 && bit_depth != 10 && bit_depth != 12) return false;
    for (uint32_t b = 0; b < num_batches; ++b) {
        if (batches[b].num_blocks && batches[b].tx_size < static_cast<uint32_t>(Av1TxSize::COUNT) &&
            impl_->get_specialized(kname, batches[b].tx_size) == nil)
            return false;
    }
    const auto t0 = Clock::now();
    void* cb_handle = impl_->queue->begin_command_buffer();
    if (!cb_handle) return false;
    uint64_t pixels = 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setBuffer:(__bridge id<MTLBuffer>)edges_buf.native_handle() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)dst_buf.native_handle() offset:0 atIndex:2];
        for (uint32_t b = 0; b < num_batches; ++b) {
            const InvTxfmBatch& bt = batches[b];
            if (bt.num_blocks == 0 || bt.tx_size >= static_cast<uint32_t>(Av1TxSize::COUNT)) continue;
            id<MTLComputePipelineState> pso = impl_->get_specialized(kname, bt.tx_size);
            [enc setComputePipelineState:pso];
            const uint32_t w = kAv1TxW[bt.tx_size], h = kAv1TxH[bt.tx_size];
            IntraParamsGPU params{bt.tx_size, bt.num_blocks, dst_stride, bit_depth};
            static_assert(sizeof(IntraBlockDesc) == sizeof(IntraDrBlockDesc), "intra descriptor sizes differ");
            [enc setBuffer:(__bridge id<MTLBuffer>)descs_buf.native_handle()
                    offset:static_cast<NSUInteger>(bt.first_desc) * sizeof(IntraBlockDesc)
                   atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            const NSUInteger total = static_cast<NSUInteger>(bt.num_blocks) * w * h;
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            pixels += total;
        }
        [enc endEncoding];
    }
    const auto t_enc = Clock::now();
    double gpu_ms = impl_->queue->commit_and_wait(cb_handle);
    const auto t1 = Clock::now();
    if (metrics) {
        metrics->encode_ms     = elapsed_ms(t0, t_enc);
        metrics->wall_ms       = elapsed_ms(t0, t1);
        metrics->gpu_kernel_ms = gpu_ms;
        metrics->pixel_ops     = pixels;
    }
    return true;
}

}  // namespace metalav1
