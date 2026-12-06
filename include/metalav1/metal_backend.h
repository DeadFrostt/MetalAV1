#pragma once

#include "metalav1/command_queue.h"
#include "metalav1/memory_manager.h"
#include "metalav1/types.h"

#include <cstdint>
#include <memory>
#include <string>

namespace metalav1 {

class MetalBackend {
public:
    MetalBackend();
    ~MetalBackend();

    MetalBackend(const MetalBackend&)            = delete;
    MetalBackend& operator=(const MetalBackend&) = delete;

    // Initializes MTLDevice, loads compiled metallib, builds compute pipeline states.
    // If metallib_path is empty, searches alongside the executable and current directory.
    bool initialize(const std::string& metallib_path = "", uint32_t max_in_flight = 4);
    bool is_initialized() const noexcept;

    DeviceInfo     device_info() const;
    MemoryManager& memory_manager();
    CommandQueue&  command_queue();

    // --- Batched SAD & SSD (8-bit and 10-bit) using pre-allocated unified-memory BufferHandles ---
    bool dispatch_sad_u8(const BufferHandle& src_buf, uint32_t src_stride,
                         const BufferHandle& ref_buf, uint32_t ref_stride,
                         const BufferHandle& pairs_buf, uint32_t num_pairs,
                         BlockSize block_size, BufferHandle& out_sad_buf,
                         DispatchMetrics* metrics = nullptr);

    bool dispatch_sad_u16(const BufferHandle& src_buf, uint32_t src_stride,
                          const BufferHandle& ref_buf, uint32_t ref_stride,
                          const BufferHandle& pairs_buf, uint32_t num_pairs,
                          BlockSize block_size, BufferHandle& out_sad_buf,
                          DispatchMetrics* metrics = nullptr);

    bool dispatch_ssd_u8(const BufferHandle& src_buf, uint32_t src_stride,
                         const BufferHandle& ref_buf, uint32_t ref_stride,
                         const BufferHandle& pairs_buf, uint32_t num_pairs,
                         BlockSize block_size, BufferHandle& out_ssd_buf,
                         DispatchMetrics* metrics = nullptr);

    bool dispatch_ssd_u16(const BufferHandle& src_buf, uint32_t src_stride,
                          const BufferHandle& ref_buf, uint32_t ref_stride,
                          const BufferHandle& pairs_buf, uint32_t num_pairs,
                          BlockSize block_size, BufferHandle& out_ssd_buf,
                          DispatchMetrics* metrics = nullptr);

    // --- Batched Integer-Pel Exhaustive Motion Estimation (8-bit and 10-bit) ---
    bool dispatch_me_u8(const BufferHandle& src_buf, uint32_t width, uint32_t height, uint32_t src_stride,
                        const BufferHandle& ref_buf, uint32_t ref_stride,
                        const BufferHandle& blocks_buf, uint32_t num_blocks,
                        BlockSize block_size, int32_t search_rx, int32_t search_ry,
                        BufferHandle& out_mvs_buf, DispatchMetrics* metrics = nullptr);

    bool dispatch_me_u16(const BufferHandle& src_buf, uint32_t width, uint32_t height, uint32_t src_stride,
                         const BufferHandle& ref_buf, uint32_t ref_stride,
                         const BufferHandle& blocks_buf, uint32_t num_blocks,
                         BlockSize block_size, int32_t search_rx, int32_t search_ry,
                         BufferHandle& out_mvs_buf, DispatchMetrics* metrics = nullptr);

    // Async version for multi-frame-in-flight pipelining (returns SubmissionHandle without blocking).
    SubmissionHandle dispatch_me_u8_async(const BufferHandle& src_buf, uint32_t width, uint32_t height,
                                          uint32_t src_stride, const BufferHandle& ref_buf, uint32_t ref_stride,
                                          const BufferHandle& blocks_buf, uint32_t num_blocks,
                                          BlockSize block_size, int32_t search_rx, int32_t search_ry,
                                          BufferHandle& out_mvs_buf);

    // --- SVT-AV1 Style 64x64 Superblock Multi-Partition ME (outputs all 85 partitions per SB) ---
    bool dispatch_me_sb64_multip_u8(const BufferHandle& src_buf, uint32_t width, uint32_t height, uint32_t src_stride,
                                    const BufferHandle& ref_buf, uint32_t ref_stride,
                                    const BufferHandle& sb_blocks_buf, uint32_t num_sbs,
                                    int32_t search_rx, int32_t search_ry,
                                    BufferHandle& out_multip_buf, DispatchMetrics* metrics = nullptr);

    // --- 2-Level Hierarchical Motion Estimation (GPU 2x2 downsample + coarse HME + fine ME) ---
    bool dispatch_hme_u8(const BufferHandle& src_buf, uint32_t width, uint32_t height, uint32_t src_stride,
                         const BufferHandle& ref_buf, uint32_t ref_stride,
                         BlockSize block_size, int32_t coarse_rx, int32_t coarse_ry,
                         int32_t fine_rx, int32_t fine_ry,
                         BufferHandle& out_mvs_buf, DispatchMetrics* metrics = nullptr);

    // --- Normative AV1 inverse transform + reconstruction (dst = clip(pred + inv_txfm(coeff))) ---
    // All batches are encoded into ONE command buffer (one sync). bit_depth = 8 uses u8 planes,
    // 10 uses u16 planes (12-bit unsupported: GPU butterflies are 32-bit) (strides in samples). Bit-exact with SVT-AV1 C / dav1d.
    bool dispatch_inv_txfm_add(const InvTxfmBatch* batches, uint32_t num_batches, uint32_t bit_depth,
                               const BufferHandle& coeffs_buf, const BufferHandle& descs_buf,
                               const BufferHandle& pred_buf, uint32_t pred_stride,
                               BufferHandle& dst_buf, uint32_t dst_stride,
                               DispatchMetrics* metrics = nullptr);

    // --- AV1 non-directional intra prediction (DC family, V, H, SMOOTH*, PAETH) ---
    // batches[i].first_desc indexes IntraBlockDesc entries; one command buffer for all batches.
    bool dispatch_intra_pred(const InvTxfmBatch* batches, uint32_t num_batches, uint32_t bit_depth,
                             const BufferHandle& edges_buf, const BufferHandle& descs_buf,
                             BufferHandle& dst_buf, uint32_t dst_stride, DispatchMetrics* metrics = nullptr);

    // --- AV1 directional intra prediction (zones 1/2/3, V/H at 90/180, upsampled edges) ---
    bool dispatch_intra_dr(const InvTxfmBatch* batches, uint32_t num_batches, uint32_t bit_depth,
                           const BufferHandle& edges_buf, const BufferHandle& descs_buf,
                           BufferHandle& dst_buf, uint32_t dst_stride, DispatchMetrics* metrics = nullptr);

    // --- In-place intra edge preparation (corner filter, edge filter, 2x upsample) ---
    bool dispatch_intra_edge_prep(uint32_t num_blocks, uint32_t bit_depth, BufferHandle& edges_buf,
                                  const BufferHandle& ops_buf, DispatchMetrics* metrics = nullptr);

private:
    bool dispatch_intra_common(const char* kernel_name, const InvTxfmBatch* batches, uint32_t num_batches,
                               uint32_t bit_depth, const BufferHandle& edges_buf, const BufferHandle& descs_buf,
                               BufferHandle& dst_buf, uint32_t dst_stride, DispatchMetrics* metrics);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace metalav1
