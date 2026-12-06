#pragma once

#include "metalav1/metal_backend.h"
#include "metalav1/types.h"

#include <cstdint>

namespace metalav1 {

struct WorkloadDescriptor {
    uint32_t    num_blocks     = 0;
    uint32_t    num_candidates = 1;
    BlockSize   block_size     = BlockSize::B16x16;
    PixelFormat format         = PixelFormat::U8;
    bool        is_hierarchical = false;
};

class WorkloadScheduler {
public:
    explicit WorkloadScheduler(MetalBackend* metal_backend, uint32_t cpu_threads = 0);

    void        set_mode(BackendMode mode) noexcept { mode_ = mode; }
    BackendMode mode() const noexcept { return mode_; }
    uint32_t    cpu_threads() const noexcept { return cpu_threads_; }

    // Decides optimal execution backend based on workload characteristics & hardware capabilities.
    BackendMode select_backend(const WorkloadDescriptor& desc) const noexcept;

    // Executes integer-pel ME using Auto, CPU NEON, Metal, or Hybrid CPU+GPU split.
    bool execute_me_u8(const BufferHandle& src_buf, uint32_t width, uint32_t height, uint32_t src_stride,
                       const BufferHandle& ref_buf, uint32_t ref_stride,
                       const BufferHandle& blocks_buf, uint32_t num_blocks,
                       BlockSize block_size, int32_t search_rx, int32_t search_ry,
                       BufferHandle& out_mvs_buf, DispatchMetrics* metrics = nullptr);

private:
    MetalBackend* metal_       = nullptr;
    BackendMode   mode_        = BackendMode::Auto;
    uint32_t      cpu_threads_ = 1;
};

}  // namespace metalav1
