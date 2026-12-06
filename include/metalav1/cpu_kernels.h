#pragma once

#include "metalav1/types.h"

#include <cstdint>

namespace metalav1 {

// --- Scalar Reference Implementations (ground truth for unit tests) ---
uint32_t sad_block_scalar_u8(const uint8_t* src, uint32_t src_stride,
                             const uint8_t* ref, uint32_t ref_stride,
                             uint32_t block_size);

uint32_t sad_block_scalar_u16(const uint16_t* src, uint32_t src_stride,
                              const uint16_t* ref, uint32_t ref_stride,
                              uint32_t block_size);

uint64_t ssd_block_scalar_u8(const uint8_t* src, uint32_t src_stride,
                             const uint8_t* ref, uint32_t ref_stride,
                             uint32_t block_size);

uint64_t ssd_block_scalar_u16(const uint16_t* src, uint32_t src_stride,
                              const uint16_t* ref, uint32_t ref_stride,
                              uint32_t block_size);

void batch_sad_scalar_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                         const BlockPairDesc* pairs, uint32_t num_pairs,
                         BlockSize block_size, uint32_t* out_sad);

void batch_sad_scalar_u16(const FramePlaneViewU16& src, const FramePlaneViewU16& ref,
                          const BlockPairDesc* pairs, uint32_t num_pairs,
                          BlockSize block_size, uint32_t* out_sad);

void batch_ssd_scalar_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                         const BlockPairDesc* pairs, uint32_t num_pairs,
                         BlockSize block_size, uint64_t* out_ssd);

void batch_ssd_scalar_u16(const FramePlaneViewU16& src, const FramePlaneViewU16& ref,
                          const BlockPairDesc* pairs, uint32_t num_pairs,
                          BlockSize block_size, uint64_t* out_ssd);

void me_full_search_scalar_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                              const SearchBlockDesc* blocks, uint32_t num_blocks,
                              BlockSize block_size, int32_t search_rx, int32_t search_ry,
                              MotionVectorResult* out_mvs);

void me_full_search_scalar_u16(const FramePlaneViewU16& src, const FramePlaneViewU16& ref,
                               const SearchBlockDesc* blocks, uint32_t num_blocks,
                               BlockSize block_size, int32_t search_rx, int32_t search_ry,
                               MotionVectorResult* out_mvs);

void me_sb64_multip_scalar_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                              const SearchBlockDesc* sb_blocks, uint32_t num_sbs,
                              int32_t search_rx, int32_t search_ry,
                              Sb64MultiPartitionResult* out_results);

void hme_2level_scalar_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                          BlockSize block_size, int32_t coarse_rx, int32_t coarse_ry,
                          int32_t fine_rx, int32_t fine_ry,
                          MotionVectorResult* out_mvs);

// --- Optimized ARM NEON + DotProd Implementations (Single-Threaded & Multi-Threaded) ---
uint32_t sad_block_neon_u8(const uint8_t* src, uint32_t src_stride,
                           const uint8_t* ref, uint32_t ref_stride,
                           uint32_t block_size);

uint32_t sad_block_neon_u16(const uint16_t* src, uint32_t src_stride,
                            const uint16_t* ref, uint32_t ref_stride,
                            uint32_t block_size);

uint64_t ssd_block_neon_u8(const uint8_t* src, uint32_t src_stride,
                           const uint8_t* ref, uint32_t ref_stride,
                           uint32_t block_size);

uint64_t ssd_block_neon_u16(const uint16_t* src, uint32_t src_stride,
                            const uint16_t* ref, uint32_t ref_stride,
                            uint32_t block_size);

void batch_sad_neon_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                       const BlockPairDesc* pairs, uint32_t num_pairs,
                       BlockSize block_size, uint32_t* out_sad, uint32_t num_threads = 1);

void batch_sad_neon_u16(const FramePlaneViewU16& src, const FramePlaneViewU16& ref,
                        const BlockPairDesc* pairs, uint32_t num_pairs,
                        BlockSize block_size, uint32_t* out_sad, uint32_t num_threads = 1);

void batch_ssd_neon_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                       const BlockPairDesc* pairs, uint32_t num_pairs,
                       BlockSize block_size, uint64_t* out_ssd, uint32_t num_threads = 1);

void batch_ssd_neon_u16(const FramePlaneViewU16& src, const FramePlaneViewU16& ref,
                        const BlockPairDesc* pairs, uint32_t num_pairs,
                        BlockSize block_size, uint64_t* out_ssd, uint32_t num_threads = 1);

// Uses 4-way horizontal NEON DotProd SAD (matching SVT-AV1's sadwxhx4d_neon_dotprod strategy).
void me_full_search_neon_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                            const SearchBlockDesc* blocks, uint32_t num_blocks,
                            BlockSize block_size, int32_t search_rx, int32_t search_ry,
                            MotionVectorResult* out_mvs, uint32_t num_threads = 1);

void me_full_search_neon_u16(const FramePlaneViewU16& src, const FramePlaneViewU16& ref,
                             const SearchBlockDesc* blocks, uint32_t num_blocks,
                             BlockSize block_size, int32_t search_rx, int32_t search_ry,
                             MotionVectorResult* out_mvs, uint32_t num_threads = 1);

void me_sb64_multip_neon_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                            const SearchBlockDesc* sb_blocks, uint32_t num_sbs,
                            int32_t search_rx, int32_t search_ry,
                            Sb64MultiPartitionResult* out_results, uint32_t num_threads = 1);

void hme_2level_neon_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                        BlockSize block_size, int32_t coarse_rx, int32_t coarse_ry,
                        int32_t fine_rx, int32_t fine_ry,
                        MotionVectorResult* out_mvs, uint32_t num_threads = 1);

// Direct upstream SVT-AV1 NEON DotProd kernel baseline (enabled when METALAV1_HAS_SVT_AV1=1).
bool has_svt_av1_baseline() noexcept;
void me_full_search_svt_neon_u8(const FramePlaneViewU8& src, const FramePlaneViewU8& ref,
                                const SearchBlockDesc* blocks, uint32_t num_blocks,
                                BlockSize block_size, int32_t search_rx, int32_t search_ry,
                                MotionVectorResult* out_mvs, uint32_t num_threads = 1);

}  // namespace metalav1
