// MetalAV1 exact GPU HME: platform-independent runtime (job bookkeeping, lookup, staged planning).
//
// The device side is behind `Executor`: svt_exact_hme.mm implements it with Metal, and
// tools/host_emu/ implements it on the CPU so the SVT-AV1 integration (job enumeration, the
// level-1 planning pass, lookups) can be built and verified byte-exact on any host.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "metalav1/svt_hme_bridge.h"

namespace metalav1::hme {

// GPU job layout (must match svt_sad_loop.metal).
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
    uint32_t best_sad;  // 0xFFFFFFFF: no position evaluated
    int16_t  x;
    int16_t  y;
};
static_assert(sizeof(SadLoopResultGPU) == 8, "layout must match svt_sad_loop.metal");

// One padded SVT plane copied into the batch arena at arena_off.
struct PlaneMap {
    const uint8_t* base;
    size_t         bytes;
    size_t         arena_off;
};

// Kernel variants. kNarrow: block_w <= 16 and block_h <= 16 (pre-HME, HME level 0). kWide: block_w and
// block_h <= 32 (HME level 1 on 32x32 quarter-resolution blocks).
enum class Kernel { kNarrow, kWide };

constexpr uint32_t kNarrowMaxW = 16, kNarrowMaxH = 16;
constexpr uint32_t kWideMaxW = 32, kWideMaxH = 32;

// One launched batch. results() is valid once the completion callback reported success.
class DeviceBatch {
public:
    virtual ~DeviceBatch() = default;
    virtual const SadLoopResultGPU* results() const = 0;
    virtual void                    wait()          = 0;  // blocks until the device finished
};

class Executor {
public:
    virtual ~Executor() = default;
    // Copies `maps` (synchronously, before returning) into one arena of `arena_bytes`, then runs
    // `jobs` with `kernel`. `on_done(ok, device_ms)` is called exactly once, from any thread, unless
    // launch() returns nullptr. `repeat` > 1 dispatches the batch several times (benchmarking only).
    virtual std::unique_ptr<DeviceBatch> launch(const std::vector<PlaneMap>& maps, size_t arena_bytes,
                                                const std::vector<SadLoopJobGPU>& jobs, Kernel kernel, int repeat,
                                                std::function<void(bool ok, double device_ms)> on_done) = 0;
};

// Defined by the platform backend (Metal in svt_exact_hme.mm, CPU in tools/host_emu). Returns nullptr
// if no device is available, which disables exact HME.
std::unique_ptr<Executor> make_executor();

// Reference semantics of SVT-AV1's svt_sad_loop_kernel_c() for one job over arena-relative offsets.
// Used by the CPU executor and by tests.
SadLoopResultGPU reference_sad_loop(const uint8_t* arena, const SadLoopJobGPU& j);

}  // namespace metalav1::hme
