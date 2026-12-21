// MetalAV1 host emulator: builds the SVT-AV1 integration on any host (no Metal) for verification.
//
// - The exact-HME runtime (src/backend/svt_exact_hme_core.cpp) runs unchanged; its Executor here
//   computes each batch on CPU worker threads with SVT's reference svt_sad_loop_kernel_c() semantics,
//   asynchronously, like the GPU. This exercises everything except the Metal kernel itself: job
//   enumeration, the level-1 planner, lookups, the not-ready fallback and the release/cancel paths.
// - Every other GPU bridge (legacy approximate ME, lookahead brain, intra partition, exact CDEF,
//   capture) is stubbed as "unavailable", so the encoder takes its CPU path there.
//
// Environment (emulator only):
//   METALAV1_EMU_THREADS=N      worker threads per batch (default 4)
//   METALAV1_EMU_DELAY_US=N     extra latency before each batch completes (tests the not-ready path)
//   METALAV1_EMU_CORRUPT=1      mirror every result position in its window (negative test: the encode must
//                               change, which proves the results are really consumed)
#include "svt_exact_hme_core.h"

#include "metalav1/svt_cdef_bridge.h"
#include "metalav1/svt_capture.h"
#include "metalav1/svt_me_bridge.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace metalav1::hme {
namespace {

int env_int(const char* name, int def) {
    const char* e = std::getenv(name);
    return e ? std::atoi(e) : def;
}

class CpuBatch final : public DeviceBatch {
public:
    std::vector<uint8_t>          arena;
    std::vector<SadLoopJobGPU>    jobs;
    std::vector<SadLoopResultGPU> out;
    std::mutex                    mtx;
    std::condition_variable       cv;
    bool                          finished = false;
    std::thread                   worker;

    ~CpuBatch() override {
        if (worker.joinable()) {
            if (worker.get_id() == std::this_thread::get_id()) {
                worker.detach();
            } else {
                worker.join();
            }
        }
    }
    const SadLoopResultGPU* results() const override { return out.data(); }
    void                    wait() override {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [this] { return finished; });
    }
};

class CpuExecutor final : public Executor {
public:
    std::unique_ptr<DeviceBatch> launch(const std::vector<PlaneMap>& maps, size_t arena_bytes,
                                        const std::vector<SadLoopJobGPU>& jobs, Kernel kernel, int repeat,
                                        std::function<void(bool, double)> on_done) override {
        (void)repeat;
        const uint32_t max_w = kernel == Kernel::kWide ? kWideMaxW : kNarrowMaxW;
        const uint32_t max_h = kernel == Kernel::kWide ? kWideMaxH : kNarrowMaxH;
        for (const auto& j : jobs)
            if (j.block_w > max_w || j.block_h > max_h) return nullptr;  // the Metal kernel would refuse too
        auto b = std::make_unique<CpuBatch>();
        b->arena.resize(arena_bytes);
        for (const auto& m : maps) std::memcpy(b->arena.data() + m.arena_off, m.base, m.bytes);
        b->jobs = jobs;
        b->out.resize(jobs.size());
        CpuBatch*  raw     = b.get();
        const int  threads = std::max(1, env_int("METALAV1_EMU_THREADS", 4));
        const int  delay   = env_int("METALAV1_EMU_DELAY_US", 0);
        const bool corrupt = env_int("METALAV1_EMU_CORRUPT", 0) != 0;
        b->worker = std::thread([raw, threads, delay, corrupt, done = std::move(on_done)]() mutable {
            const auto        t0 = std::chrono::steady_clock::now();
            std::atomic<size_t> next{0};
            auto              work = [&] {
                for (size_t i; (i = next.fetch_add(1)) < raw->jobs.size();) {
                    SadLoopResultGPU r = reference_sad_loop(raw->arena.data(), raw->jobs[i]);
                    if (corrupt && r.best_sad != 0xFFFFFFFFu) {
                        r.x = (int16_t)(raw->jobs[i].sa_w - 1 - r.x);  // mirror the position in the window
                        r.y = (int16_t)(raw->jobs[i].sa_h - 1 - r.y);
                    }
                    raw->out[i] = r;
                }
            };
            std::vector<std::thread> pool;
            for (int t = 1; t < threads; ++t) pool.emplace_back(work);
            work();
            for (auto& t : pool) t.join();
            if (delay > 0) std::this_thread::sleep_for(std::chrono::microseconds(delay));
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            {
                std::lock_guard<std::mutex> lk(raw->mtx);
                raw->finished = true;
            }
            raw->cv.notify_all();
            done(true, ms);
            done = nullptr;
        });
        return b;
    }
};

}  // namespace

std::unique_ptr<Executor> make_executor() {
    return std::make_unique<CpuExecutor>();
}

}  // namespace metalav1::hme

// ---- Stubs: every other GPU bridge reports "unavailable" ----
namespace {

std::atomic<int>      g_emu_enc_mode{-1};
std::atomic<uint64_t> g_approx_requests{0};
std::atomic<uint64_t> g_approx_last_pic{0};

// Mirrors SvtMetalMePipeline::configure(): the approximate lane runs at METALAV1_ME_EXACT=0, or by default
// from enc_mode 8 up (the runtime refuses submissions when it is off; the stub only counts them).
bool emu_approx_active() {
    const char* g = std::getenv("METALAV1_GPU");
    if (g && std::atoi(g) == 0) return false;
    if (const char* x = std::getenv("METALAV1_ME_EXACT")) return std::atoi(x) == 0;
    return g_emu_enc_mode.load() >= 8;
}

}  // namespace

extern "C" {

int metalav1_svt_is_enabled(void) {
    const char* g = std::getenv("METALAV1_GPU");
    return (g && std::atoi(g) == 0) ? 0 : 1;
}
void metalav1_svt_configure(int enc_mode) {
    g_emu_enc_mode.store(enc_mode);
    metalav1_hme_configure(enc_mode);
}
int metalav1_svt_brain_level(void) {
    return 0;
}
uint32_t metalav1_svt_brain_mask(void) {
    return 0;
}
int metalav1_svt_get_sb_brain(uint64_t, uint32_t, uint32_t, uint32_t, MetalAv1SbBrain*) {
    return 0;
}
uint32_t metalav1_svt_md_thread_boost(void) {
    return 0;
}
int metalav1_svt_submit_frame_me_async(const MetalAv1FrameMeRequest* req) {
    // No Metal here: the request is never executed, the encoder runs its CPU ME. Counting the requests that
    // reach the runtime lets verify_me_gate.sh check which pictures the SVT-side gates let through.
    if (emu_approx_active() && req) {
        g_approx_requests.fetch_add(1, std::memory_order_relaxed);
        g_approx_last_pic.store(req->picture_number, std::memory_order_relaxed);
    }
    return 0;
}
int metalav1_svt_fetch_sb_me(uint64_t, uint32_t, uint32_t, const uint8_t[METALAV1_SVT_MAX_LISTS],
                             uint32_t[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST][METALAV1_SVT_SB64_PU_COUNT],
                             uint32_t[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST][METALAV1_SVT_SB64_PU_COUNT],
                             uint32_t[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST],
                             uint64_t[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST],
                             int16_t[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST],
                             int16_t[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST]) {
    return 0;
}
void metalav1_svt_release_frame_me(uint64_t) {}
int  metalav1_svt_intra_part_enabled(void) {
    return 0;
}
int metalav1_svt_submit_intra_part(uint64_t, const MetalAv1PlaneDesc*, uint32_t, uint32_t) {
    return 0;
}
int metalav1_svt_get_sb_intra_part(uint64_t, uint32_t, uint32_t, uint32_t[METALAV1_SVT_SB64_PU_COUNT],
                                   uint8_t[METALAV1_SVT_SB64_PU_COUNT]) {
    return 0;
}
void metalav1_svt_release_intra_part(uint64_t) {}
void metalav1_svt_shutdown(void) {
    const uint64_t n   = g_approx_requests.exchange(0, std::memory_order_relaxed);
    const uint64_t pic = g_approx_last_pic.exchange(0, std::memory_order_relaxed);
    const char*    s   = std::getenv("METALAV1_STATS");
    if (s && std::atoi(s) != 0) {
        std::fprintf(stderr, "[MetalAV1 emu] approximate ME requests=%llu (last picture=%llu)\n",
                     (unsigned long long)n, (unsigned long long)pic);
    }
}

int metalav1_cdef_exact_enabled(void) {
    return 0;
}
int metalav1_cdef_submit(const MetalAv1CdefFrame*) {
    return 0;
}
int metalav1_cdef_fetch(uint64_t, uint32_t, MetalAv1CdefFb*) {
    return 0;
}
void metalav1_cdef_release(uint64_t) {}
void metalav1_cdef_count_verify(int) {}

int metalav1_capture_enabled(void) {
    return 0;
}
void metalav1_capture_intra(const MetalAv1IntraCapture*) {}
void metalav1_capture_recon(const MetalAv1ReconCapture*) {}

}  // extern "C"
