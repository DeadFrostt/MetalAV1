#include "metalav1/scheduler.h"
#include "metalav1/cpu_kernels.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

namespace metalav1 {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

WorkloadScheduler::WorkloadScheduler(MetalBackend* metal_backend, uint32_t cpu_threads)
    : metal_(metal_backend) {
    if (cpu_threads > 0) {
        cpu_threads_ = cpu_threads;
    } else {
        uint32_t hw  = std::thread::hardware_concurrency();
        cpu_threads_ = hw > 0 ? hw : 4;
    }
}

BackendMode WorkloadScheduler::select_backend(const WorkloadDescriptor& desc) const noexcept {
    if (mode_ != BackendMode::Auto) {
        if ((mode_ == BackendMode::Metal || mode_ == BackendMode::Hybrid) &&
            (metal_ == nullptr || !metal_->is_initialized())) {
            return BackendMode::CpuNeonMT;
        }
        return mode_;
    }

    if (metal_ == nullptr || !metal_->is_initialized()) {
        return BackendMode::CpuNeonMT;
    }

    const uint64_t b   = static_cast<uint64_t>(desc.block_size);
    const uint64_t ops = static_cast<uint64_t>(desc.num_blocks) *
                         static_cast<uint64_t>(desc.num_candidates) * b * b;

    // Empirically calibrated crossover heuristics (to be refined against Apple M4 benchmarks):
    // - Small single-pass workloads (< 32M pixel ops for u8, < 16M for u10) stay on NEON to avoid
    //   command-buffer submission overhead (~60-120 us).
    // - Large workloads dispatch to Metal (or Hybrid when very large).
    const uint64_t gpu_threshold = (desc.format == PixelFormat::U10) ? 16'000'000ULL : 32'000'000ULL;
    if (ops < gpu_threshold || desc.num_blocks < 64) {
        return BackendMode::CpuNeonMT;
    }
    return BackendMode::Metal;
}

bool WorkloadScheduler::execute_me_u8(const BufferHandle& src_buf, uint32_t width, uint32_t height, uint32_t src_stride,
                                      const BufferHandle& ref_buf, uint32_t ref_stride,
                                      const BufferHandle& blocks_buf, uint32_t num_blocks,
                                      BlockSize block_size, int32_t search_rx, int32_t search_ry,
                                      BufferHandle& out_mvs_buf, DispatchMetrics* metrics) {
    if (num_blocks == 0) return false;

    const uint32_t num_cands = static_cast<uint32_t>(2 * search_rx + 1) * static_cast<uint32_t>(2 * search_ry + 1);
    WorkloadDescriptor desc{num_blocks, num_cands, block_size, PixelFormat::U8, false};
    BackendMode chosen = select_backend(desc);

    if (chosen == BackendMode::Metal) {
        return metal_->dispatch_me_u8(src_buf, width, height, src_stride, ref_buf, ref_stride,
                                      blocks_buf, num_blocks, block_size, search_rx, search_ry,
                                      out_mvs_buf, metrics);
    }

    const FramePlaneViewU8 src_view{src_buf.as<const uint8_t>(), width, height, src_stride};
    const FramePlaneViewU8 ref_view{ref_buf.as<const uint8_t>(), width, height, ref_stride};
    const auto* blocks_ptr = blocks_buf.as<const SearchBlockDesc>();
    auto*       out_ptr    = out_mvs_buf.as<MotionVectorResult>();

    if (chosen == BackendMode::Hybrid && metal_ != nullptr && metal_->is_initialized() && num_blocks >= 256) {
        // Concurrent CPU + GPU split: 60% GPU / 40% CPU NEON MT overlapped on unified memory
        // (balanced to measured Apple M4 throughput ratio ~625 GPix/s GPU vs ~440 GPix/s 10-core CPU).
        const uint32_t gpu_blocks = (num_blocks * 6) / 10;
        const uint32_t cpu_blocks = num_blocks - gpu_blocks;

        BufferHandle gpu_blk_buf = metal_->memory_manager().acquire(gpu_blocks * sizeof(SearchBlockDesc));
        BufferHandle gpu_out_buf = metal_->memory_manager().acquire(gpu_blocks * sizeof(MotionVectorResult));
        std::memcpy(gpu_blk_buf.data(), blocks_ptr, gpu_blocks * sizeof(SearchBlockDesc));

        const auto t0 = Clock::now();
        SubmissionHandle sub = metal_->dispatch_me_u8_async(
            src_buf, width, height, src_stride, ref_buf, ref_stride,
            gpu_blk_buf, gpu_blocks, block_size, search_rx, search_ry, gpu_out_buf);

        // Execute CPU slice concurrently while GPU executes its slice!
        me_full_search_neon_u8(src_view, ref_view, blocks_ptr + gpu_blocks, cpu_blocks,
                               block_size, search_rx, search_ry, out_ptr + gpu_blocks, cpu_threads_);

        sub.wait();
        std::memcpy(out_ptr, gpu_out_buf.data(), gpu_blocks * sizeof(MotionVectorResult));
        const auto t1 = Clock::now();

        if (metrics) {
            const uint64_t b = static_cast<uint64_t>(block_size);
            metrics->wall_ms       = elapsed_ms(t0, t1);
            metrics->gpu_kernel_ms = sub.gpu_kernel_ms();
            metrics->encode_ms     = 0.0;
            metrics->pixel_ops     = static_cast<uint64_t>(num_blocks) * num_cands * b * b;
        }
        return true;
    }

    const auto t0 = Clock::now();
    if (chosen == BackendMode::CpuScalar) {
        me_full_search_scalar_u8(src_view, ref_view, blocks_ptr, num_blocks,
                                 block_size, search_rx, search_ry, out_ptr);
    } else if (chosen == BackendMode::CpuNeon) {
        me_full_search_neon_u8(src_view, ref_view, blocks_ptr, num_blocks,
                               block_size, search_rx, search_ry, out_ptr, 1);
    } else {
        me_full_search_neon_u8(src_view, ref_view, blocks_ptr, num_blocks,
                               block_size, search_rx, search_ry, out_ptr, cpu_threads_);
    }
    const auto t1 = Clock::now();

    if (metrics) {
        const uint64_t b = static_cast<uint64_t>(block_size);
        metrics->wall_ms       = elapsed_ms(t0, t1);
        metrics->gpu_kernel_ms = 0.0;
        metrics->encode_ms     = 0.0;
        metrics->pixel_ops     = static_cast<uint64_t>(num_blocks) * num_cands * b * b;
    }
    return true;
}

}  // namespace metalav1
