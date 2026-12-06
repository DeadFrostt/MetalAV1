#pragma once

#include <cstdint>
#include <string>

namespace metalav1 {

enum class BlockSize : uint32_t {
    B8x8   = 8,
    B16x16 = 16,
    B32x32 = 32,
    B64x64 = 64,
};

enum class PixelFormat : uint32_t {
    U8  = 8,
    U10 = 10,
};

enum class BackendMode : uint32_t {
    Auto      = 0,
    CpuScalar = 1,
    CpuNeon   = 2,
    CpuNeonMT = 3,
    Metal     = 4,
    Hybrid    = 5,
};

enum class StorageMode : uint32_t {
    Shared  = 0,
    Private = 1,
};

// Matches Metal shader struct layout (16 bytes, 4-byte aligned).
struct alignas(4) BlockPairDesc {
    uint32_t src_x;
    uint32_t src_y;
    uint32_t ref_x;
    uint32_t ref_y;
};
static_assert(sizeof(BlockPairDesc) == 16, "BlockPairDesc layout mismatch");

// Matches Metal shader struct layout (16 bytes).
struct alignas(4) SearchBlockDesc {
    uint32_t src_x;
    uint32_t src_y;
    int16_t  center_x;
    int16_t  center_y;
    uint32_t reserved;
};
static_assert(sizeof(SearchBlockDesc) == 16, "SearchBlockDesc layout mismatch");

// Matches Metal shader struct layout (8 bytes).
struct alignas(4) MotionVectorResult {
    int16_t  mvx;
    int16_t  mvy;
    uint32_t sad;
};
static_assert(sizeof(MotionVectorResult) == 8, "MotionVectorResult layout mismatch");

// Mirrors SVT-AV1 open-loop ME 64x64 superblock partition hierarchy:
//   [0]      : 64x64 (1 block)
//   [1..4]   : 32x32 (4 blocks, row-major 2x2)
//   [5..20]  : 16x16 (16 blocks, row-major 4x4)
//   [21..84] : 8x8   (64 blocks, row-major 8x8)
inline constexpr uint32_t kSb64PartitionCount = 85;
inline constexpr uint32_t kSb64Offset64x64    = 0;
inline constexpr uint32_t kSb64Offset32x32    = 1;
inline constexpr uint32_t kSb64Offset16x16    = 5;
inline constexpr uint32_t kSb64Offset8x8      = 21;

struct Sb64MultiPartitionResult {
    MotionVectorResult partitions[kSb64PartitionCount];
};
static_assert(sizeof(Sb64MultiPartitionResult) == kSb64PartitionCount * sizeof(MotionVectorResult),
              "Sb64MultiPartitionResult layout mismatch");

// One AV1 transform block for the GPU reconstruction kernels (matches av1_recon.metal).
// Coefficients use SVT-AV1's inverse-transform input layout: min(h,32) rows of min(w,32)
// int32 dequantized coefficients starting at coeff_offset.
struct alignas(4) InvTxfmBlockDesc {
    uint32_t x;
    uint32_t y;
    uint32_t tx_type;       // AV1 TxType 0..15 (must be legal for tx_size)
    uint32_t coeff_offset;  // element offset into the int32 coefficient buffer
};
static_assert(sizeof(InvTxfmBlockDesc) == 16, "InvTxfmBlockDesc layout mismatch");

// AV1 TxSize enumeration (same order as the spec / SVT-AV1).
enum class Av1TxSize : uint32_t {
    TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64, TX_4X8, TX_8X4, TX_8X16, TX_16X8, TX_16X32,
    TX_32X16, TX_32X64, TX_64X32, TX_4X16, TX_16X4, TX_8X32, TX_32X8, TX_16X64, TX_64X16, COUNT
};
inline constexpr uint32_t kAv1TxW[19] = {4, 8, 16, 32, 64, 4, 8, 8, 16, 16, 32, 32, 64, 4, 16, 8, 32, 16, 64};
inline constexpr uint32_t kAv1TxH[19] = {4, 8, 16, 32, 64, 8, 4, 16, 8, 32, 16, 64, 32, 16, 4, 32, 8, 64, 16};
// Number of int32 coefficients the inverse transform reads (64-point sizes keep only 32 rows/cols).
inline constexpr uint32_t av1_tx_coeff_count(uint32_t tx) {
    return (kAv1TxW[tx] < 32 ? kAv1TxW[tx] : 32) * (kAv1TxH[tx] < 32 ? kAv1TxH[tx] : 32);
}

// One intra-predicted block (matches av1_intra.metal). mode: bits 0..7 AV1 PredictionMode
// (DC=0, V=1, H=2, SMOOTH=9, SMOOTH_V=10, SMOOTH_H=11, PAETH=12), bit 8 have_left, bit 9 have_above
// (DC only). Edge buffer (uint16 for every bit depth) at edge_offset: [top_left, above[0..w-1], left[0..h-1]].
struct alignas(4) IntraBlockDesc {
    uint32_t x;
    uint32_t y;
    uint32_t mode;
    uint32_t edge_offset;
};
static_assert(sizeof(IntraBlockDesc) == 16, "IntraBlockDesc layout mismatch");

// Directional intra (av1_intra.metal). Edge region per block = 2 * kIntraEdgeSide uint16 samples:
// above[i] at edge_offset + kIntraEdgeOrigin + i, left[i] at edge_offset + kIntraEdgeSide + kIntraEdgeOrigin + i,
// valid for i in [-16, 272). above[-1] and left[-1] both hold the top-left sample.
inline constexpr uint32_t kIntraEdgeSide   = 288;
inline constexpr uint32_t kIntraEdgeOrigin = 16;

struct alignas(4) IntraDrBlockDesc {
    uint32_t x;
    uint32_t y;
    uint32_t angle_ups;    // bits 0..8 p_angle (1..269), bit 9 upsample_above, bit 10 upsample_left
    uint32_t edge_offset;
};
static_assert(sizeof(IntraDrBlockDesc) == 16, "IntraDrBlockDesc layout mismatch");

// Edge preparation ops, applied in upstream order: corner -> filter above -> filter left ->
// upsample above -> upsample left.
struct alignas(4) IntraEdgeOpsDesc {
    uint32_t edge_offset;
    uint8_t  corner;
    uint8_t  ab_le;
    uint8_t  strength_above;
    uint8_t  strength_left;
    uint16_t n_filt_above;
    uint16_t n_filt_left;
    uint16_t n_up_above;
    uint16_t n_up_left;
};
static_assert(sizeof(IntraEdgeOpsDesc) == 16, "IntraEdgeOpsDesc layout mismatch");

// A batch of same-size transform blocks inside one multi-size reconstruction submission.
struct InvTxfmBatch {
    uint32_t tx_size    = 0;        // Av1TxSize value
    uint32_t first_desc = 0;        // index of first InvTxfmBlockDesc in the shared descriptor buffer
    uint32_t num_blocks = 0;
};

struct DispatchMetrics {
    double   wall_ms       = 0.0;
    double   gpu_kernel_ms = 0.0;
    double   encode_ms     = 0.0;
    uint64_t pixel_ops     = 0;
};

struct DeviceInfo {
    std::string name;
    uint32_t    max_threads_per_threadgroup = 0;
    uint32_t    simd_width                  = 0;
    uint64_t    recommended_working_set     = 0;
    uint64_t    threadgroup_memory_bytes    = 0;
    bool        has_unified_memory          = false;
};

struct FramePlaneViewU8 {
    const uint8_t* data   = nullptr;
    uint32_t       width  = 0;
    uint32_t       height = 0;
    uint32_t       stride = 0;
};

struct FramePlaneViewU16 {
    const uint16_t* data   = nullptr;
    uint32_t        width  = 0;
    uint32_t        height = 0;
    uint32_t        stride = 0;  // stride in uint16_t samples
};

}  // namespace metalav1
