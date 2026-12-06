// Standalone microbenchmark of the production SVT open-loop GPU ME pipeline (svt_me_pipeline.mm),
// driven through its C bridge exactly as pd_process.c / motion_estimation.c drive it, on synthetic
// 1080p frames with the request shapes SVT-AV1 issues at fast presets (traced with METALAV1_ME_TRACE).
//
// Reports GPU time per frame (avg of the pipeline's GPUStart/End stats) and wall time per frame for
//   - back-to-back submission of a mini-GOP (steady state), and
//   - submission with an idle gap between frames (GPU clock ramp-down, as in a CPU-bound encoder).
// Use METALAV1_ME_PROFILE_SKIP=1|2|4 to drop HME L0 / HME L1 / SB64 stages for per-stage costs.
//
//   ./build/metalav1/bin/metalav1_bench_svt_me [--frames 240] [--gap-us 0] [--preset-shape p12|p8|p4]
#include "metalav1/svt_me_bridge.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Plane {
    std::vector<uint8_t> mem;
    MetalAv1PlaneDesc    desc{};
};

// Textured synthetic plane with a global shift so ME has real motion to find.
Plane make_plane(uint32_t w, uint32_t h, uint32_t border, int shift_x, int shift_y, uint32_t seed) {
    Plane p;
    const uint32_t stride = w + 2 * border;
    p.mem.resize(static_cast<size_t>(stride) * (h + 2 * border));
    std::mt19937 rng(seed);
    for (uint32_t y = 0; y < h + 2 * border; ++y)
        for (uint32_t x = 0; x < stride; ++x) {
            const int sx = static_cast<int>(x) + shift_x, sy = static_cast<int>(y) + shift_y;
            const double v = 128 + 50 * std::sin(sx * 0.07) * std::cos(sy * 0.05) + 30 * std::sin((sx + sy) * 0.013);
            p.mem[static_cast<size_t>(y) * stride + x] = static_cast<uint8_t>(std::clamp<int>(int(v) + int(rng() % 9) - 4, 0, 255));
        }
    p.desc = {p.mem.data() + static_cast<size_t>(border) * stride + border, w, h, stride, border};
    return p;
}

Plane downsample(const Plane& s, uint32_t factor, uint32_t border) {
    const uint32_t w = s.desc.width / factor, h = s.desc.height / factor;
    Plane p;
    const uint32_t stride = w + 2 * border;
    p.mem.assign(static_cast<size_t>(stride) * (h + 2 * border), 128);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            uint32_t acc = 0;
            for (uint32_t dy = 0; dy < factor; ++dy)
                for (uint32_t dx = 0; dx < factor; ++dx)
                    acc += s.desc.y_buffer[static_cast<size_t>(y * factor + dy) * s.desc.stride + x * factor + dx];
            p.mem[static_cast<size_t>(y + border) * stride + x + border] = static_cast<uint8_t>(acc / (factor * factor));
        }
    p.desc = {p.mem.data() + static_cast<size_t>(border) * stride + border, w, h, stride, border};
    return p;
}

struct Pic {
    Plane full, quarter, sixteenth;
};

}  // namespace

int main(int argc, char** argv) {
    int frames = 240, gap_us = 0;
    std::string shape = "p12";
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--frames") && i + 1 < argc) frames = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--gap-us") && i + 1 < argc) gap_us = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--preset-shape") && i + 1 < argc) shape = argv[++i];
    }
    setenv("METALAV1_STATS", "1", 0);
    if (!metalav1_svt_is_enabled()) {
        std::fprintf(stderr, "GPU ME pipeline not available\n");
        return 1;
    }
    metalav1_svt_configure(shape == "p4" ? 4 : (shape == "p8" ? 8 : 12));

    const uint32_t W = 1920, H = 1088, B = 80;  // SVT pads 1080p to 1088 rows; border as in SVT PA buffers
    std::vector<Pic> pics;
    const int npics = 17;  // one 16-frame mini-GOP + its base reference
    for (int i = 0; i < npics; ++i) {
        Pic p;
        p.full      = make_plane(W, H, B, i * 3, i * 2, 1000 + i);
        p.quarter   = downsample(p.full, 2, B / 2);
        p.sixteenth = downsample(p.full, 4, B / 4);
        pics.push_back(std::move(p));
    }

    // Request shapes traced from SVT-AV1 (METALAV1_ME_TRACE): radii per temporal distance.
    auto radii = [&](int dist, int& me_rx, int& me_ry, int& l0x, int& l0y, int& l1x, int& l1y) {
        l1x = 4;
        l1y = 1;
        if (shape == "p4") { me_rx = 13; me_ry = 9; l0x = 32; l0y = 24; return; }
        if (shape == "p8") { me_rx = dist <= 1 ? 4 : 7; me_ry = dist <= 1 ? 2 : 3; }
        else { me_rx = 4; me_ry = 2; }
        l0x = std::min(32, std::max(8, 4 * dist));
        l0y = std::min(24, std::max(8, 4 * dist));
    };
    // Decode order of a 16-frame hierarchical mini-GOP and each picture's two refs (L0 past, L1 future).
    const int order[16] = {16, 8, 4, 2, 1, 3, 6, 5, 7, 12, 10, 9, 11, 14, 13, 15};

    using Clock = std::chrono::steady_clock;
    std::vector<double> wall;
    uint64_t pic_num = 1000;
    int done = 0;
    const auto t_all0 = Clock::now();
    while (done < frames) {
        // Pre-submit the whole mini-GOP (as pd_process.c does), then consume in order.
        std::vector<uint64_t> ids;
        for (int k = 0; k < 16 && done + k < frames; ++k) {
            const int cur = order[k];
            int dist = cur & -cur;  // hierarchical distance to its references
            if (cur == 16) dist = 16;
            const int r0 = cur - dist, r1 = std::min(16, cur + dist);
            MetalAv1FrameMeRequest req{};
            req.picture_number = ++pic_num;
            req.aligned_width = W;
            req.aligned_height = H;
            req.sbs_x = W / 64;
            req.sbs_y = H / 64;
            req.sub_sad = 1;
            req.enable_hme_l0 = 1;
            req.enable_hme_l1 = 1;
            req.is_ref = 1;
            req.hme_prune_pct = 5;
            req.enc_mode = static_cast<uint8_t>(shape == "p4" ? 4 : (shape == "p8" ? 8 : 12));
            req.src_full = pics[cur].full.desc;
            req.src_quarter = pics[cur].quarter.desc;
            req.src_sixteenth = pics[cur].sixteenth.desc;
            const int refs[2] = {r0, cur == 16 ? 0 : r1};
            req.num_refs = 2;
            for (int r = 0; r < 2; ++r) {
                MetalAv1RefDesc& rd = req.refs[r];
                rd.picture_number = 900000 + refs[r];  // stable ids => plane cache hits like the encoder
                rd.full = pics[refs[r]].full.desc;
                rd.quarter = pics[refs[r]].quarter.desc;
                rd.sixteenth = pics[refs[r]].sixteenth.desc;
                radii(std::max(1, std::abs(cur - refs[r])), rd.me_rx, rd.me_ry, rd.hme_l0_rx, rd.hme_l0_ry,
                      rd.hme_l1_rx, rd.hme_l1_ry);
                rd.list_index = static_cast<uint8_t>(r);
                rd.ref_index = 0;
            }
            if (!metalav1_svt_submit_frame_me_async(&req)) {
                std::fprintf(stderr, "submit failed (fallback)\n");
                return 1;
            }
            ids.push_back(req.picture_number);
        }
        for (uint64_t id : ids) {
            const auto t0 = Clock::now();
            uint32_t sad[2][4][85], mv[2][4][85], zz[2][4];
            uint64_t hs[2][4];
            int16_t sx[2][4], sy[2][4];
            const uint8_t nref[2] = {1, 1};
            if (!metalav1_svt_fetch_sb_me(id, 0, 2, nref, sad, mv, zz, hs, sx, sy)) {
                std::fprintf(stderr, "fetch failed\n");
                return 1;
            }
            metalav1_svt_release_frame_me(id);
            wall.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            ++done;
            if (gap_us) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
        }
    }
    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_all0).count();
    std::printf("shape=%s frames=%d gap=%dus: throughput %.3f ms/frame (%.0f fps GPU-ME capacity)\n", shape.c_str(),
                done, gap_us, total_ms / done, 1000.0 * done / total_ms);
    metalav1_svt_shutdown();  // prints avg_gpu_kernel / wait stats (METALAV1_STATS=1)
    return 0;
}
