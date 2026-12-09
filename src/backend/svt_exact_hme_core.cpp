// MetalAV1 exact GPU HME runtime (see include/metalav1/svt_hme_bridge.h and svt_exact_hme_core.h).
// Platform independent: the device is reached only through metalav1::hme::Executor.
#include "svt_exact_hme_core.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace metalav1::hme {

SadLoopResultGPU reference_sad_loop(const uint8_t* arena, const SadLoopJobGPU& j) {
    // svt_sad_loop_kernel_c(): rows top to bottom, columns left to right, strict '<'.
    SadLoopResultGPU r{0xFFFFFFFFu, 0, 0};
    uint64_t         best = ~0ull;
    const bool       skip = j.skip_search_line && j.block_w == 16 && j.block_h <= 16;
    for (int y = 0; y < j.sa_h; ++y) {
        if (skip && (y & 1) == 0) continue;
        const uint8_t* ref_row = arena + j.ref_off + (size_t)y * j.src_stride_raw;
        for (int x = 0; x < j.sa_w; ++x) {
            uint32_t sad = 0;
            for (uint32_t r = 0; r < j.block_h; ++r) {
                const uint8_t* s = arena + j.src_off + (size_t)r * j.src_stride;
                const uint8_t* q = ref_row + x + (size_t)r * j.ref_stride;
                for (uint32_t c = 0; c < j.block_w; ++c) sad += (uint32_t)std::abs((int)s[c] - (int)q[c]);
            }
            if (sad < best) {
                best       = sad;
                r.best_sad = sad;
                r.x        = (int16_t)x;
                r.y        = (int16_t)y;
            }
        }
    }
    return r;
}

namespace {

constexpr size_t kMaxFrames       = 160;
constexpr int    kMaxDefaultPreset = 5;

using Clock = std::chrono::steady_clock;

thread_local bool tl_in_planner = false;

struct Frame;
struct Batch;
// Per-thread cache of recently looked-up frames, validated via each Frame's retired flag instead of
// a global generation counter so other frames' submit/release calls never evict a busy thread's
// working set. Also holds a per-SB job cursor so sequential lookups within an SB hit in O(1).
struct TlFrameCache {
    static constexpr size_t kCap = 4;
    struct Entry {
        const void*            owner = nullptr;
        uint64_t               pic   = ~0ull;
        std::shared_ptr<Frame> f;
    };
    Entry        entries[kCap];
    size_t       next       = 0;
    const Batch* cur_batch  = nullptr;
    uint32_t     cur_sb     = ~0u;
    uint32_t     cur_pos    = 0;
};
thread_local TlFrameCache tl_frame;

bool same_key(const MetalAv1SadLoopJob& a, const MetalAv1SadLoopJob& b) {
    return a.src == b.src && a.ref == b.ref && a.src_stride == b.src_stride && a.ref_stride == b.ref_stride &&
           a.src_stride_raw == b.src_stride_raw && a.block_w == b.block_w && a.block_h == b.block_h &&
           a.sa_w == b.sa_w && a.sa_h == b.sa_h && a.skip_search_line == b.skip_search_line;
}

// One device submission (a stage of one picture).
struct Batch {
    std::vector<MetalAv1SadLoopJob>    jobs;
    std::vector<std::vector<uint32_t>> sb_jobs;  // job indices per 64x64 block
    std::unique_ptr<DeviceBatch>       dev;
    std::atomic<bool>                  done{false};
    std::atomic<bool>                  failed{false};
};

struct Frame {
    uint64_t picture_number = 0;
    uint32_t num_sbs        = 0;

    std::mutex                          mtx;      // guards batches (writers and retire())
    std::vector<std::shared_ptr<Batch>> batches;  // stage 1, then stage 2 (if planned)
    // Lock-free view of the first two batches for lookup(): written once (under mtx) before nslots
    // publishes it; the Batch objects are owned by `batches` and never move.
    Batch*                slot[2] = {nullptr, nullptr};
    std::atomic<uint32_t> nslots{0};
    std::atomic<bool>     retired{false};

    // Stage-2 planner. plan_mtx is held while the planner runs and its batch is launched (the launch
    // copies SVT planes, which must still be alive), and by release() to wait for that.
    std::mutex          plan_mtx;
    MetalAv1HmePlanFn   plan_fn   = nullptr;
    MetalAv1HmePlanFree plan_free = nullptr;
    std::atomic<void*>  plan_ctx{nullptr};
    volatile int        cancel = 0;
    // Stage 2 starts once stage 1 is both published in `batches` and complete; whichever happens
    // second enqueues the planner.
    std::atomic<int> plan_gate{0};
    // Set once the planner has finished (or will never run). Only METALAV1_HME_WAIT=1 looks at it.
    std::atomic<bool> plan_settled{false};

    // Deferred stage 1 (metalav1_hme_submit_deferred): the enumeration itself runs on the worker
    // thread, under plan_mtx like the planner.
    MetalAv1HmeEnumFn   defer_fn   = nullptr;
    MetalAv1HmePlanFree defer_free = nullptr;
    std::atomic<void*>  defer_ctx{nullptr};

    void free_plan() {
        void* ctx = plan_ctx.exchange(nullptr);
        if (ctx && plan_free) plan_free(ctx);
    }
    void free_defer() {
        void* ctx = defer_ctx.exchange(nullptr);
        if (ctx && defer_free) defer_free(ctx);
    }
    // Frees the planner (and a pending enumeration) without running them (cancelled, failed, refused).
    void drop_plan() {
        free_defer();
        free_plan();
        plan_settled.store(true, std::memory_order_release);
    }
};

class ExactHme {
public:
    static ExactHme& instance() {
        static ExactHme inst;
        return inst;
    }

    bool enabled() {
        std::call_once(env_init_once_, [this] { init_env(); });
        if (!env_enabled_ || !active_.load(std::memory_order_acquire)) return false;
        std::call_once(exec_init_once_, [this] { init_executor(); });
        return enabled_;
    }

    // Preset default: on at enc_mode <= kMaxDefaultPreset, where it measured faster (P2 +5%,
    // P4 +4-11%); at faster presets the per-picture job enumeration on the picture-decision thread
    // costs more than the offload saves (P10 -9%). METALAV1_ME_EXACT=1/0 overrides.
    void configure(int enc_mode) {
        std::call_once(env_init_once_, [this] { init_env(); });
        const char* m       = std::getenv("METALAV1_HME_MAX_PRESET");  // tuning: highest preset with exact HME on
        const int   max_def = m ? std::atoi(m) : kMaxDefaultPreset;
        if (!env_set_) active_.store(enc_mode <= max_def, std::memory_order_release);
        // Measured on Apple M4: stage-2 HME L1 arrives after ME reaches most blocks (~95% gpu not
        // ready) and burns +6 ms GPU + 1.5 ms CPU/frame (-4.5% at P4). Keep stage 2 opt-in via
        // METALAV1_HME_L1=1 for encoder runs while leaving unit tests (no configure() call) active.
        if (!l1_env_set_) stage2_ = false;
    }

    int submit(uint64_t pic, uint32_t num_sbs, const MetalAv1PlaneDesc* planes, uint32_t num_planes,
               const MetalAv1SadLoopJob* jobs, uint32_t num_jobs, MetalAv1HmePlanFn plan_fn,
               MetalAv1HmePlanFree plan_free, void* plan_ctx) {
        auto give_up = [&] {
            if (plan_ctx && plan_free) plan_free(plan_ctx);
            return 0;
        };
        if (!enabled() || num_jobs == 0 || num_sbs == 0) return give_up();
        {
            // The picture-decision hook can run twice for a picture (mini-GOP pre-submission, then
            // the per-picture hook); the first submission stands.
            std::lock_guard<std::mutex> lk(mtx_);
            if (frames_.count(pic)) {
                give_up();
                return 1;
            }
        }
        const auto t0 = Clock::now();

        auto f            = std::make_shared<Frame>();
        f->picture_number = pic;
        f->num_sbs        = num_sbs;
        if (plan_fn && stage2_) {
            f->plan_fn   = plan_fn;
            f->plan_free = plan_free;
            f->plan_ctx.store(plan_ctx);
        } else {
            if (plan_ctx && plan_free) plan_free(plan_ctx);
            f->plan_settled.store(true, std::memory_order_release);
        }

        {
            // Publish before launching: the stage-2 planner (started by stage 1's completion) looks
            // the picture up like any ME thread.
            std::lock_guard<std::mutex> lk(mtx_);
            if (frames_.count(pic)) {
                f->free_plan();
                return 1;
            }
            if (frames_.size() >= kMaxFrames) evict_oldest_locked();
            frames_[pic] = f;
            bump_gen_locked();
        }
        if (!build_batch(f, planes, num_planes, jobs, num_jobs, /*stage=*/0)) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                auto it = frames_.find(pic);
                if (it != frames_.end() && it->second == f) {
                    frames_.erase(it);
                    bump_gen_locked();
                }
            }
            f->free_plan();
            return 0;
        }
        frames_submitted_.fetch_add(1, std::memory_order_relaxed);
        submit_us_.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count(),
                             std::memory_order_relaxed);
        return 1;
    }

    // Registers the picture now and runs its stage-1 enumeration on the worker thread.
    int submit_deferred(uint64_t pic, MetalAv1HmeEnumFn fn, MetalAv1HmePlanFree free_fn, void* ctx) {
        if (!enabled() || !fn) {
            if (ctx && free_fn) free_fn(ctx);
            return 0;
        }
        auto f            = std::make_shared<Frame>();
        f->picture_number = pic;
        f->defer_fn       = fn;
        f->defer_free     = free_fn;
        f->defer_ctx.store(ctx);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (frames_.count(pic)) {  // first submission stands
                f->free_defer();
                return 1;
            }
            if (frames_.size() >= kMaxFrames) evict_oldest_locked();
            frames_[pic] = f;
            bump_gen_locked();
        }
        enqueue_plan(f);
        return 1;
    }

    int lookup(uint64_t pic, const MetalAv1SadLoopJob* key, uint64_t* best_sad, int16_t* x, int16_t* y) {
        Frame*     f       = find_frame(pic);
        const bool planner = tl_in_planner;
        auto       miss    = [&] {
            if (stats_on_) (planner ? plan_misses_ : misses_).fetch_add(1, std::memory_order_relaxed);
            return 0;
        };
        if (!f) return miss();
        if (wait_for_gpu_ && !planner) {
            // Testing mode: also wait for deferred enumeration and the level-1 planner, so misses
            // measure prediction only.
            while (!f->plan_settled.load(std::memory_order_acquire) && !f->cancel) std::this_thread::yield();
        }
        const uint32_t nb = f->nslots.load(std::memory_order_acquire);
        for (uint32_t bi = 0; bi < nb; ++bi) {
            Batch& b = *f->slot[bi];
            if (key->sb_index >= b.sb_jobs.size()) continue;
            const auto& list = b.sb_jobs[key->sb_index];
            const size_t n   = list.size();
            if (n == 0) continue;

            // SVT queries an SB's window searches in enumeration order, so start from the per-thread
            // cursor for (batch, sb_index) and hit on the first comparison >99% of the time.
            size_t start = 0;
            if (tl_frame.cur_batch == &b && tl_frame.cur_sb == key->sb_index && tl_frame.cur_pos < n) {
                start = tl_frame.cur_pos;
            }
            uint32_t matched_idx = ~0u;
            size_t   matched_pos = 0;
            for (size_t k = 0; k < n; ++k) {
                const size_t   pos = (start + k < n) ? (start + k) : (start + k - n);
                const uint32_t idx = list[pos];
                if (same_key(b.jobs[idx], *key)) {
                    matched_idx = idx;
                    matched_pos = pos;
                    break;
                }
            }
            if (matched_idx == ~0u) continue;
            tl_frame.cur_batch = &b;
            tl_frame.cur_sb    = key->sb_index;
            tl_frame.cur_pos   = (matched_pos + 1 < n) ? (uint32_t)(matched_pos + 1) : 0u;

            if (!b.done.load(std::memory_order_acquire)) {
                // GPU and CPU compute identical results, so instead of stalling an ME thread the
                // CPU kernel runs whenever the GPU is behind (output is the same either way).
                if (!wait_for_gpu_) {
                    if (stats_on_) not_ready_[bi].fetch_add(1, std::memory_order_relaxed);
                    return 0;
                }
                const auto t0 = Clock::now();
                b.dev->wait();
                while (!b.done.load(std::memory_order_acquire)) std::this_thread::yield();
                wait_us_.fetch_add(
                    (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count(),
                    std::memory_order_relaxed);
                waits_.fetch_add(1, std::memory_order_relaxed);
            }
            if (b.failed.load(std::memory_order_relaxed)) return miss();
            const SadLoopResultGPU r = b.dev->results()[matched_idx];
            if (r.best_sad == 0xFFFFFFFFu) return miss();
            *best_sad = r.best_sad;
            *x        = r.x;
            *y        = r.y;
            if (stats_on_) (planner ? plan_hits_ : hits_[bi]).fetch_add(1, std::memory_order_relaxed);
            return 1;
        }
        return miss();
    }

    void release(uint64_t pic) {
        std::shared_ptr<Frame> f;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = frames_.find(pic);
            if (it == frames_.end()) return;
            f = it->second;
            frames_.erase(it);
            f->retired.store(true, std::memory_order_release);
        }
        retire(*f);
    }

    int in_planner() const { return tl_in_planner ? 1 : 0; }

    bool deferred() {
        std::call_once(env_init_once_, [this] { init_env(); });
        return defer_;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(plan_q_mtx_);
            plan_stop_ = true;
        }
        plan_cv_.notify_all();
        if (plan_thread_.joinable()) plan_thread_.join();
        std::vector<std::shared_ptr<Frame>> all;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            for (auto& kv : frames_) {
                kv.second->retired.store(true, std::memory_order_release);
                all.push_back(kv.second);
            }
            frames_.clear();
        }
        for (auto& f : all) retire(*f);
        {
            std::lock_guard<std::mutex> lk(plan_q_mtx_);
            for (auto& f : plan_q_) f->drop_plan();
            plan_q_.clear();
            plan_stop_ = false;  // a later encoder in this process starts a new planner thread
        }
        for (auto& e : tl_frame.entries) {
            e.f.reset();
            e.owner = nullptr;
        }
        tl_frame.cur_batch = nullptr;
    }

    void count_verify(int mismatch) {
        verified_.fetch_add(1, std::memory_order_relaxed);
        if (mismatch) mismatches_.fetch_add(1, std::memory_order_relaxed);
    }

    ~ExactHme() {
        shutdown();
        if (!enabled_) return;
        const char*    s   = std::getenv("METALAV1_STATS");
        const uint64_t ver = verified_.load();
        if ((s && std::atoi(s)) || ver) {
            const uint64_t fr = frames_submitted_.load();
            std::fprintf(stderr,
                         "[MetalAV1 exact HME] frames=%llu jobs=%llu hits=%llu misses=%llu (gpu not ready: %llu) | "
                         "gpu=%.2f ms/frame submit=%.2f ms/frame cpu_wait=%.2f ms total (%llu waits)",
                         (unsigned long long)fr, (unsigned long long)jobs_submitted_[0].load(),
                         (unsigned long long)hits_[0].load(), (unsigned long long)misses_.load(),
                         (unsigned long long)not_ready_[0].load(), fr ? gpu_us_.load() / 1000.0 / fr : 0.0,
                         fr ? (submit_us_.load() + defer_us_.load()) / 1000.0 / fr : 0.0, wait_us_.load() / 1000.0,
                         (unsigned long long)waits_.load());
            std::fprintf(stderr, " | %.2f Gabsdiff/frame", fr ? work_px_.load() / 1e9 / fr : 0.0);
            if (stage2_) {
                std::fprintf(stderr,
                             " | L1: planned=%llu jobs=%llu hits=%llu (gpu not ready: %llu) plan=%.2f ms/frame "
                             "(replay hits=%llu misses=%llu)",
                             (unsigned long long)planned_.load(), (unsigned long long)jobs_submitted_[1].load(),
                             (unsigned long long)hits_[1].load(), (unsigned long long)not_ready_[1].load(),
                             planned_.load() ? plan_us_.load() / 1000.0 / planned_.load() : 0.0,
                             (unsigned long long)plan_hits_.load(), (unsigned long long)plan_misses_.load());
            }
            if (ver) {
                std::fprintf(stderr, " | verify: %llu checked, %llu mismatches", (unsigned long long)ver,
                             (unsigned long long)mismatches_.load());
            }
            std::fprintf(stderr, "\n");
        }
    }

private:
    void init_env() {
        const char* g = std::getenv("METALAV1_GPU");
        if (g && std::atoi(g) == 0) return;
        const char* e = std::getenv("METALAV1_ME_EXACT");
        if (e && std::atoi(e) == 0) return;
        env_set_       = e != nullptr;
        const char* w  = std::getenv("METALAV1_HME_WAIT");  // 1 = always wait for the GPU (testing)
        wait_for_gpu_  = w && std::atoi(w) != 0;
        const char* l1 = std::getenv("METALAV1_HME_L1");  // 1 = enable stage 2 (HME level 1)
        l1_env_set_    = l1 != nullptr;
        stage2_        = !(l1 && std::atoi(l1) == 0);
        const char* a  = std::getenv("METALAV1_HME_ASYNC");  // 1 = enumerate stage 1 on the worker thread
        defer_         = a && std::atoi(a) != 0;
        const char* r  = std::getenv("METALAV1_HME_REPEAT");  // benchmarking: N dispatches per batch
        repeat_        = r ? std::max(1, std::atoi(r)) : 1;
        const char* st = std::getenv("METALAV1_STATS");
        stats_on_      = st && std::atoi(st) != 0;
        env_enabled_   = true;
    }

    void init_executor() {
        executor_ = make_executor();
        if (!executor_) return;
        enabled_ = true;
    }

    // Filters the jobs the device can run, lays the planes out in one arena and launches the batch.
    // Returns the batch (already appended to f.batches) or nullptr if nothing was launched.
    std::shared_ptr<Batch> build_batch(const std::shared_ptr<Frame>& fr, const MetalAv1PlaneDesc* planes, uint32_t num_planes,
                                       const MetalAv1SadLoopJob* jobs, uint32_t num_jobs, int stage) {
        std::vector<PlaneMap> maps;
        size_t                total = 0;
        for (uint32_t i = 0; i < num_planes; ++i) {
            const MetalAv1PlaneDesc& p = planes[i];
            if (!p.y_buffer || !p.stride) continue;
            const uint8_t* base  = p.y_buffer - (size_t)p.border * p.stride - p.border;
            const size_t   bytes = (size_t)p.stride * (p.height + 2u * p.border);
            bool           dup   = false;
            for (const auto& m : maps) dup |= (m.base == base);
            if (dup) continue;
            maps.push_back({base, bytes, total});
            total += (bytes + 63u) & ~size_t(63u);
        }
        if (maps.empty() || total > 0xFFFFFFFFull) return nullptr;

        Frame& f = *fr;
        auto   b = std::make_shared<Batch>();
        b->sb_jobs.resize(f.num_sbs);
        b->jobs.reserve(num_jobs);
        std::vector<SadLoopJobGPU> gjobs;
        gjobs.reserve(num_jobs);
        auto locate = [&](const uint8_t* first, const uint8_t* last, size_t* off) -> bool {
            for (const auto& m : maps) {
                if (first >= m.base && last < m.base + m.bytes) {
                    *off = m.arena_off + (size_t)(first - m.base);
                    return true;
                }
            }
            return false;
        };
        bool     wide = false;
        uint64_t work = 0;
        for (uint32_t i = 0; i < num_jobs; ++i) {
            const MetalAv1SadLoopJob& j = jobs[i];
            // block_h < 2: SVT's NEON kernel differs from its C reference for some 1-row blocks; leave
            // those (rare: 8-row partial superblocks) to the CPU.
            if (j.sb_index >= f.num_sbs || j.sa_w <= 0 || j.sa_h <= 0 || j.block_w == 0 || j.block_w > kWideMaxW ||
                j.block_h < 2 || j.block_h > kWideMaxH || j.src_stride_raw == 0 ||
                (j.ref_stride != j.src_stride_raw && j.ref_stride != 2 * j.src_stride_raw)) {
                continue;
            }
            {
                // The kernel stages at least one 4-position strip: (4 + block) x (block reach) samples.
                const uint32_t tile_w = (1u + ((j.block_w + 3u) >> 2)) << 2;
                if (tile_w * j.block_h > METALAV1_HME_TILE_SAMPLES) continue;
            }
            const uint8_t* src_last = j.src + (size_t)(j.block_h - 1) * j.src_stride + (j.block_w - 1);
            const uint8_t* ref_last = j.ref + (size_t)(j.sa_h - 1) * j.src_stride_raw + (size_t)(j.sa_w - 1) +
                                      (size_t)(j.block_h - 1) * j.ref_stride + (j.block_w - 1);
            size_t src_off = 0, ref_off = 0;
            if (!locate(j.src, src_last, &src_off) || !locate(j.ref, ref_last, &ref_off)) continue;
            SadLoopJobGPU g;
            g.src_off          = (uint32_t)src_off;
            g.ref_off          = (uint32_t)ref_off;
            g.src_stride       = j.src_stride;
            g.ref_stride       = j.ref_stride;
            g.src_stride_raw   = j.src_stride_raw;
            g.block_w          = j.block_w;
            g.block_h          = j.block_h;
            g.sa_w             = j.sa_w;
            g.sa_h             = j.sa_h;
            g.skip_search_line = j.skip_search_line;
            wide |= j.block_w > kNarrowMaxW || j.block_h > kNarrowMaxH;
            work += (uint64_t)j.sa_w * j.sa_h * j.block_w * j.block_h;
            b->sb_jobs[j.sb_index].push_back((uint32_t)b->jobs.size());
            b->jobs.push_back(j);
            gjobs.push_back(g);
        }
        if (gjobs.empty()) return nullptr;

        std::shared_ptr<Batch> keep = b;  // the callback must never outlive its batch
        // Stage 1's completion hands the frame to the planner thread.
        std::shared_ptr<Frame> plan_frame = (stage == 0 && f.plan_fn) ? fr : nullptr;
        auto                   self       = this;
        b->dev = executor_->launch(maps, total, gjobs, wide ? Kernel::kWide : Kernel::kNarrow, repeat_,
                                   [keep, self, plan_frame](bool ok, double ms) {
                                       if (!ok) keep->failed.store(true);
                                       self->gpu_us_.fetch_add((uint64_t)(ms * 1000.0), std::memory_order_relaxed);
                                       keep->done.store(true, std::memory_order_release);
                                       if (plan_frame) {
                                           if (!ok) {
                                               plan_frame->drop_plan();
                                           } else if (plan_frame->plan_gate.fetch_add(1) == 1) {
                                               self->enqueue_plan(plan_frame);
                                           }
                                       }
                                   });
        if (!b->dev) return nullptr;
        {
            std::lock_guard<std::mutex> lk(f.mtx);
            f.batches.push_back(b);
            const uint32_t n = f.nslots.load(std::memory_order_relaxed);
            if (n < 2) {
                f.slot[n] = b.get();
                f.nslots.store(n + 1, std::memory_order_release);
            }
        }
        if (plan_frame && plan_frame->plan_gate.fetch_add(1) == 1) enqueue_plan(plan_frame);
        jobs_submitted_[stage ? 1 : 0].fetch_add(gjobs.size(), std::memory_order_relaxed);
        work_px_.fetch_add(work, std::memory_order_relaxed);
        return b;
    }

    void enqueue_plan(const std::shared_ptr<Frame>& f) {
        {
            std::lock_guard<std::mutex> lk(plan_q_mtx_);
            if (plan_stop_ || f->cancel) {
                f->drop_plan();
                return;
            }
            if (!plan_thread_.joinable()) plan_thread_ = std::thread([this] { plan_loop(); });
            plan_q_.push_back(f);
        }
        plan_cv_.notify_one();
    }

    void plan_loop() {
        tl_in_planner = true;
        for (;;) {
            std::shared_ptr<Frame> f;
            {
                std::unique_lock<std::mutex> lk(plan_q_mtx_);
                plan_cv_.wait(lk, [this] { return plan_stop_ || !plan_q_.empty(); });
                if (plan_q_.empty()) return;  // stopping
                f = plan_q_.front();
                plan_q_.pop_front();
            }
            run_plan(f);
        }
    }

    // Deferred stage 1: enumerate on this thread, then launch like submit() does.
    void run_defer(const std::shared_ptr<Frame>& fp) {
        Frame&                      f = *fp;
        std::lock_guard<std::mutex> plk(f.plan_mtx);
        void* ctx = f.defer_ctx.load();
        if (f.cancel || !ctx) {
            f.drop_plan();
            return;
        }
        const auto          t0 = Clock::now();
        MetalAv1HmeStage    st;
        uint32_t            num_sbs   = 0;
        MetalAv1HmePlanFn   plan_fn   = nullptr;
        MetalAv1HmePlanFree plan_free = nullptr;
        void*               plan_ctx  = nullptr;
        std::memset(&st, 0, sizeof(st));
        const int ok = f.defer_fn(ctx, f.picture_number, &f.cancel, &st, &num_sbs, &plan_fn, &plan_free, &plan_ctx);
        f.free_defer();
        if (plan_fn && stage2_ && ok) {
            f.plan_fn   = plan_fn;
            f.plan_free = plan_free;
            f.plan_ctx.store(plan_ctx);
        } else if (plan_ctx && plan_free) {
            plan_free(plan_ctx);
        }
        f.num_sbs = num_sbs;
        bool launched = false;
        if (ok && !f.cancel && st.jobs && st.num_jobs && num_sbs) {
            launched = build_batch(fp, st.planes, std::min<uint32_t>(st.num_planes, METALAV1_HME_MAX_PLANES), st.jobs,
                                   st.num_jobs, /*stage=*/0) != nullptr;
        }
        std::free(st.jobs);
        if (launched) {
            frames_submitted_.fetch_add(1, std::memory_order_relaxed);
        }
        if (!launched || !f.plan_fn) f.drop_plan();
        defer_us_.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count(),
                            std::memory_order_relaxed);
    }

    void run_plan(const std::shared_ptr<Frame>& fp) {
        Frame& f = *fp;
        if (f.defer_ctx.load()) {
            run_defer(fp);
            return;
        }
        std::lock_guard<std::mutex> plk(f.plan_mtx);
        void* ctx = f.plan_ctx.load();
        if (f.cancel || !ctx) {
            f.drop_plan();
            return;
        }
        const auto       t0 = Clock::now();
        MetalAv1HmeStage st;
        std::memset(&st, 0, sizeof(st));
        const int ok = f.plan_fn(ctx, f.picture_number, &f.cancel, &st);
        f.free_plan();
        if (ok && !f.cancel && st.jobs && st.num_jobs) {
            build_batch(fp, st.planes, std::min<uint32_t>(st.num_planes, METALAV1_HME_MAX_PLANES), st.jobs,
                        st.num_jobs, /*stage=*/1);
            planned_.fetch_add(1, std::memory_order_relaxed);
        }
        std::free(st.jobs);
        plan_us_.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count(),
                           std::memory_order_relaxed);
        f.plan_settled.store(true, std::memory_order_release);
    }

    // Cancels/waits for the planner, frees its context and waits for the device.
    void retire(Frame& f) {
        f.cancel = 1;
        {
            std::lock_guard<std::mutex> plk(f.plan_mtx);  // waits for a running planner
            f.drop_plan();
        }
        std::vector<std::shared_ptr<Batch>> bs;
        {
            std::lock_guard<std::mutex> lk(f.mtx);
            bs = f.batches;
        }
        for (auto& b : bs)
            if (b->dev && !b->done.load()) b->dev->wait();
    }

    void bump_gen_locked() {}

    Frame* find_frame(uint64_t pic) {
        TlFrameCache& c = tl_frame;
        for (auto& e : c.entries) {
            if (e.owner == this && e.pic == pic && e.f) {
                if (!e.f->retired.load(std::memory_order_acquire)) {
                    return e.f.get();
                }
                e.f.reset();
                e.owner = nullptr;
                break;
            }
        }
        std::shared_ptr<Frame> f;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = frames_.find(pic);
            if (it == frames_.end()) return nullptr;
            f = it->second;
        }
        auto& dst = c.entries[c.next];
        c.next    = (c.next + 1u) & (TlFrameCache::kCap - 1u);
        dst.owner = this;
        dst.pic   = pic;
        dst.f     = std::move(f);
        return dst.f.get();
    }

    void evict_oldest_locked() {
        auto oldest = frames_.begin();
        for (auto it = frames_.begin(); it != frames_.end(); ++it)
            if (it->first < oldest->first) oldest = it;
        std::shared_ptr<Frame> f = oldest->second;
        frames_.erase(oldest);
        f->retired.store(true, std::memory_order_release);
        // Never block while holding mtx_ on a running planner: the planner calls lookup().
        f->cancel = 1;
        if (f->plan_mtx.try_lock()) {
            f->drop_plan();
            f->plan_mtx.unlock();
        }
    }

private:
    std::once_flag            env_init_once_;
    std::once_flag            exec_init_once_;
    bool                      env_enabled_  = false;
    bool                      enabled_      = false;
    bool                      wait_for_gpu_ = false;
    bool                      env_set_      = false;
    bool                      l1_env_set_   = false;
    bool                      stage2_       = true;
    bool                      defer_        = false;
    bool                      stats_on_     = false;
    int                       repeat_       = 1;
    std::atomic<bool>         active_{true};  // preset default (configure())
    std::unique_ptr<Executor> executor_;

    std::mutex                                           mtx_;
    std::unordered_map<uint64_t, std::shared_ptr<Frame>> frames_;

    std::mutex                         plan_q_mtx_;
    std::condition_variable            plan_cv_;
    std::deque<std::shared_ptr<Frame>> plan_q_;
    std::thread                        plan_thread_;
    bool                               plan_stop_ = false;

    std::atomic<uint64_t> work_px_{0}, frames_submitted_{0}, misses_{0}, gpu_us_{0}, submit_us_{0}, wait_us_{0},
        waits_{0}, verified_{0}, mismatches_{0}, planned_{0}, plan_us_{0}, plan_hits_{0}, plan_misses_{0}, defer_us_{0};
    std::atomic<uint64_t> jobs_submitted_[2]{}, hits_[2]{}, not_ready_[2]{};
};

}  // namespace
}  // namespace metalav1::hme

extern "C" {

using metalav1::hme::ExactHme;

int metalav1_hme_exact_enabled(void) {
    return ExactHme::instance().enabled() ? 1 : 0;
}

void metalav1_hme_configure(int enc_mode) {
    ExactHme::instance().configure(enc_mode);
}

int metalav1_hme_submit(uint64_t picture_number, uint32_t num_sbs, const MetalAv1PlaneDesc* planes,
                        uint32_t num_planes, const MetalAv1SadLoopJob* jobs, uint32_t num_jobs,
                        MetalAv1HmePlanFn plan, MetalAv1HmePlanFree plan_free, void* plan_ctx) {
    return ExactHme::instance().submit(
        picture_number, num_sbs, planes, num_planes, jobs, num_jobs, plan, plan_free, plan_ctx);
}

int metalav1_hme_lookup(uint64_t picture_number, const MetalAv1SadLoopJob* key, uint64_t* best_sad,
                        int16_t* x_search_center, int16_t* y_search_center) {
    return ExactHme::instance().lookup(picture_number, key, best_sad, x_search_center, y_search_center);
}

void metalav1_hme_release(uint64_t picture_number) {
    ExactHme::instance().release(picture_number);
}

int metalav1_hme_deferred_enabled(void) {
    return ExactHme::instance().deferred() ? 1 : 0;
}

int metalav1_hme_submit_deferred(uint64_t picture_number, MetalAv1HmeEnumFn enumerate, MetalAv1HmePlanFree free_ctx,
                                 void* ctx) {
    return ExactHme::instance().submit_deferred(picture_number, enumerate, free_ctx, ctx);
}

int metalav1_hme_in_planner(void) {
    return ExactHme::instance().in_planner();
}

void metalav1_hme_shutdown(void) {
    ExactHme::instance().shutdown();
}

void metalav1_hme_count_verify(int mismatch) {
    ExactHme::instance().count_verify(mismatch);
}

}  // extern "C"
