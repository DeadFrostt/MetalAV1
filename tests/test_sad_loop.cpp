// Bit-exactness test for the exact GPU HME window search (src/metal/svt_sad_loop.metal) against
// SVT-AV1's svt_sad_loop_kernel(): the C reference and the NEON/DotProd kernel the encoder runs.
// Covers random, flat (all ties), extreme (0/255) and periodic content; block widths 1..32 and
// heights 1..32 incl. the edge sizes of partial superblocks; sub-sampled strides; skip_search_line;
// windows that reach into the padded border; and repeated runs (determinism). Each round runs the
// narrow kernel (blocks <= 16x16: pre-HME / HME level 0) and the wide kernel (<= 32x32: HME level 1),
// and once through the stage-2 planner path (the way the encoder submits level-1 searches).
//
// Also built by tools/host_emu against the CPU executor (no Metal), where it checks the runtime.
#include "metalav1/svt_hme_bridge.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

extern "C" {
void svt_sad_loop_kernel_c(uint8_t* src, uint32_t src_stride, uint8_t* ref, uint32_t ref_stride, uint32_t block_height,
                           uint32_t block_width, uint64_t* best_sad, int16_t* x_search_center,
                           int16_t* y_search_center, uint32_t src_stride_raw, uint8_t skip_search_line,
                           int16_t search_area_width, int16_t search_area_height);
#if defined(__aarch64__)
void svt_sad_loop_kernel_neon_dotprod(uint8_t* src, uint32_t src_stride, uint8_t* ref, uint32_t ref_stride,
                                      uint32_t block_height, uint32_t block_width, uint64_t* best_sad,
                                      int16_t* x_search_center, int16_t* y_search_center, uint32_t src_stride_raw,
                                      uint8_t skip_search_line, int16_t search_area_width,
                                      int16_t search_area_height);
#endif
}

namespace {

struct Plane {
    uint32_t             width, height, stride, border;
    std::vector<uint8_t> mem;
    uint8_t*             origin() { return mem.data() + (size_t)border * stride + border; }
    MetalAv1PlaneDesc    desc() { return {origin(), width, height, stride, border}; }
};

Plane make_plane(uint32_t w, uint32_t h, uint32_t border, int regime, std::mt19937& rng) {
    Plane p{w, h, (w + 2 * border + 63) & ~63u, border, {}};
    p.mem.resize((size_t)p.stride * (h + 2 * border));
    std::uniform_int_distribution<int> u8(0, 255);
    const int                          flat = u8(rng);
    for (size_t i = 0; i < p.mem.size(); ++i) {
        const uint32_t x = (uint32_t)(i % p.stride), y = (uint32_t)(i / p.stride);
        switch (regime) {
        case 0: p.mem[i] = (uint8_t)u8(rng); break;                                 // random
        case 1: p.mem[i] = (uint8_t)flat; break;                                    // flat: every position ties
        case 2: p.mem[i] = (u8(rng) & 1) ? 255 : 0; break;                          // extremes
        case 3: p.mem[i] = (uint8_t)(((x % 4) * 60 + (y % 3) * 20) & 0xFF); break;  // periodic: many ties
        default: p.mem[i] = (uint8_t)(64 + (u8(rng) & 15)); break;                  // low contrast
        }
    }
    return p;
}

// Stage-2 planner used by the test: hands back a prepared job list as the picture's second batch.
struct TestPlan {
    std::vector<MetalAv1PlaneDesc>  planes;
    std::vector<MetalAv1SadLoopJob> jobs;
    int*                            freed;
};

int test_plan(void* ctx, uint64_t, const volatile int*, MetalAv1HmeStage* out) {
    TestPlan* p = static_cast<TestPlan*>(ctx);
    out->num_planes = (uint32_t)p->planes.size();
    for (size_t i = 0; i < p->planes.size(); ++i) out->planes[i] = p->planes[i];
    out->jobs = static_cast<MetalAv1SadLoopJob*>(std::malloc(p->jobs.size() * sizeof(MetalAv1SadLoopJob)));
    std::memcpy(out->jobs, p->jobs.data(), p->jobs.size() * sizeof(MetalAv1SadLoopJob));
    out->num_jobs = (uint32_t)p->jobs.size();
    return 1;
}

void test_plan_free(void* ctx) {
    TestPlan* p = static_cast<TestPlan*>(ctx);
    ++*p->freed;
    delete p;
}

}  // namespace

int main() {
    setenv("METALAV1_HME_WAIT", "1", 1);  // the encoder falls back to the CPU when the GPU is behind; the test waits
    if (!metalav1_hme_exact_enabled()) {
        std::printf("SKIP: exact GPU HME unavailable (no Metal device or METALAV1_GPU=0)\n");
        return 77;
    }
    std::mt19937 rng(12345);
    int          failures = 0;
    uint64_t     checked  = 0;

    for (int round = 0; round < 10; ++round) {
        const int          regime = round % 5;
        std::vector<Plane> planes;
        planes.push_back(make_plane(480, 270, 16, regime, rng));  // source (1/16-res 1080p)
        for (int r = 0; r < 3; ++r) planes.push_back(make_plane(480, 270, 16, regime == 1 ? 0 : regime, rng));
        if (regime == 1) planes[1] = planes[0];  // identical frames: zero SAD everywhere

        const uint32_t                  num_sbs = 64;
        std::vector<MetalAv1SadLoopJob> jobs;
        std::uniform_int_distribution<int> d(0, 1 << 30);
        for (int i = 0; i < 3000; ++i) {
            Plane&         src  = planes[0];
            Plane&         ref  = planes[1 + d(rng) % 3];
            const bool     sub  = d(rng) % 4 != 0;
            static const uint16_t widths[] = {16, 16, 16, 16, 4, 6, 8, 12, 14, 10, 2, 1, 24, 32, 5, 13};
            const uint16_t bw   = widths[d(rng) % 16];
            const uint16_t bh_full = (uint16_t)(1 + d(rng) % (bw > 16 ? 32 : 16));
            const uint16_t bh   = sub ? (uint16_t)(bh_full >> 1) : bh_full;
            if (bh == 0) continue;
            const int16_t  sa_w = (int16_t)((d(rng) % 3 == 0) ? 1 + d(rng) % 7
                                            : (d(rng) % 4 == 0 ? 8 * (1 + d(rng) % 62) : 8 * (1 + d(rng) % 12)));
            const int16_t  sa_h = (int16_t)(1 + d(rng) % (d(rng) % 5 == 0 ? 300 : 40));
            const uint8_t  skip = (uint8_t)(d(rng) % 3 == 0);
            // Window top-left anywhere such that every read stays inside the padded plane.
            const int max_x = (int)ref.width + (int)ref.border - (sa_w - 1) - bw;
            const int max_y = (int)ref.height + (int)ref.border - (sa_h - 1) - bh_full;
            const int min_x = -(int)ref.border, min_y = -(int)ref.border;
            if (max_x < min_x || max_y < min_y) continue;
            const int wx = min_x + d(rng) % (max_x - min_x + 1);
            const int wy = min_y + d(rng) % (max_y - min_y + 1);
            const int sx = d(rng) % (int)(src.width - bw + 1);
            const int sy = d(rng) % (int)(src.height - bh_full + 1);

            MetalAv1SadLoopJob j;
            j.src              = src.origin() + (ptrdiff_t)sy * src.stride + sx;
            j.ref              = ref.origin() + (ptrdiff_t)wy * ref.stride + wx;
            j.src_stride       = sub ? src.stride * 2 : src.stride;
            j.ref_stride       = sub ? ref.stride * 2 : ref.stride;
            j.src_stride_raw   = ref.stride;
            j.block_w          = bw;
            j.block_h          = bh;
            j.sa_w             = sa_w;
            j.sa_h             = sa_h;
            j.skip_search_line = skip;
            j.sb_index         = (uint32_t)(i % num_sbs);
            jobs.push_back(j);
        }
        std::vector<MetalAv1PlaneDesc> descs;
        for (auto& p : planes) descs.push_back(p.desc());

        std::vector<MetalAv1SadLoopJob> narrow;
        for (const auto& j : jobs)
            if (j.block_w <= 16 && j.block_h <= 16) narrow.push_back(j);

        auto check = [&](uint64_t pic, const MetalAv1SadLoopJob& j, bool via_planner) {
            uint64_t c_sad = 0, g_sad = ~0ull;
            int16_t  c_x = -1, c_y = -1, g_x = -1, g_y = -1;
            svt_sad_loop_kernel_c((uint8_t*)j.src, j.src_stride, (uint8_t*)j.ref, j.ref_stride, j.block_h, j.block_w,
                                  &c_sad, &c_x, &c_y, j.src_stride_raw, j.skip_search_line, j.sa_w, j.sa_h);
            // A window with no evaluated position (skip_search_line with one row) must be a miss.
            // ... and 1-row blocks are left to the CPU (SVT's NEON and C kernels disagree on some).
            const bool none = (j.skip_search_line && j.block_w == 16 && j.block_h <= 16 && j.sa_h == 1) ||
                              j.block_h < 2 || j.block_w > 32 || j.block_h > 32;
            int hit = metalav1_hme_lookup(pic, &j, &g_sad, &g_x, &g_y);
            // The planner's batch is published asynchronously after stage 1 completes.
            for (int t = 0; via_planner && !none && !hit && t < 5000; ++t) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                hit = metalav1_hme_lookup(pic, &j, &g_sad, &g_x, &g_y);
            }
            ++checked;
            const bool bad = none ? hit != 0 : (!hit || g_sad != c_sad || g_x != c_x || g_y != c_y);
            bool       neon_bad = false;
            uint64_t   n_sad    = 0;
            int16_t    n_x = -1, n_y = -1;
#if defined(__aarch64__)
            // The encoder runs the NEON kernel; flag any disagreement with it too.
            svt_sad_loop_kernel_neon_dotprod((uint8_t*)j.src, j.src_stride, (uint8_t*)j.ref, j.ref_stride, j.block_h,
                                             j.block_w, &n_sad, &n_x, &n_y, j.src_stride_raw, j.skip_search_line,
                                             j.sa_w, j.sa_h);
            neon_bad = !none && hit && (g_sad != n_sad || g_x != n_x || g_y != n_y);
#endif
            if ((bad || neon_bad) && failures++ < 15) {
                std::printf(
                    "MISMATCH round=%d regime=%d pic=%llu blk=%ux%u sa=%dx%d skip=%u sub=%d hit=%d c=(%llu,%d,%d) "
                    "neon=(%llu,%d,%d) gpu=(%llu,%d,%d)\n",
                    round, regime, (unsigned long long)pic, j.block_w, j.block_h, j.sa_w, j.sa_h,
                    j.skip_search_line, j.src_stride != j.src_stride_raw, hit, (unsigned long long)c_sad, c_x, c_y,
                    (unsigned long long)n_sad, n_x, n_y, (unsigned long long)g_sad, g_x, g_y);
            }
        };

        // pic +0/+1: narrow kernel only (twice: determinism); +2: wide kernel (mixed sizes);
        // +3: narrow stage 1, then every job again as the planner's stage 2 (wide kernel).
        for (int pass = 0; pass < 4; ++pass) {
            const uint64_t                         pic   = (uint64_t)round * 10 + pass;
            const std::vector<MetalAv1SadLoopJob>& stage = pass == 2 ? jobs : narrow;
            int                                    freed = 0;
            TestPlan*                              plan  = nullptr;
            if (pass == 3) plan = new TestPlan{descs, jobs, &freed};
            if (!metalav1_hme_submit(pic, num_sbs, descs.data(), (uint32_t)descs.size(), stage.data(),
                                     (uint32_t)stage.size(), plan ? test_plan : nullptr,
                                     plan ? test_plan_free : nullptr, plan)) {
                std::printf("FAIL: submit rejected\n");
                return 1;
            }
            if (pass == 3) {
                for (const auto& j : jobs)
                    if (j.block_w > 16 || j.block_h > 16) check(pic, j, true);  // only stage 2 has these
            } else {
                for (const auto& j : stage) check(pic, j, false);
            }
            metalav1_hme_release(pic);
            if (pass == 3 && freed != 1) {
                std::printf("FAIL: planner context freed %d times\n", freed);
                ++failures;
            }
        }
    }
    // Release before the planner ran: the context must still be freed exactly once.
    {
        int       freed = 0;
        Plane     a     = make_plane(64, 64, 16, 0, rng);
        auto      desc  = a.desc();
        auto*     plan  = new TestPlan{{desc}, {}, &freed};
        MetalAv1SadLoopJob j{};
        j.src = j.ref = a.origin();
        j.src_stride = j.ref_stride = j.src_stride_raw = a.stride;
        j.block_w = j.block_h = 8;
        j.sa_w = j.sa_h = 8;
        metalav1_hme_submit(999999, 1, &desc, 1, &j, 1, test_plan, test_plan_free, plan);
        metalav1_hme_release(999999);
        metalav1_hme_shutdown();
        if (freed != 1) {
            std::printf("FAIL: cancelled planner context freed %d times\n", freed);
            ++failures;
        }
    }
    std::printf("%s: %llu window searches, %d mismatches\n", failures ? "FAIL" : "PASS",
                (unsigned long long)checked, failures);
    return failures ? 1 : 0;
}
