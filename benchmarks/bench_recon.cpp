// Throughput benchmark: normative AV1 inverse transform + reconstruction for one full
// 1080p luma plane (1920x1088), Metal GPU vs the kernels SVT-AV1 ships on Apple Silicon
// (8-bit: dav1d NEON inverse transform; 10-bit: SVT NEON), single-threaded and spread
// across all cores. Reports GPU kernel time AND wall time (encode + commit + wait),
// median / p95 / stddev. Outputs are cross-checked bit-exact before timing.
//
//   ./build/bin/metalav1_bench_recon [--iters 15] [--warmup 3] [--json out.json]
#include "metalav1/metal_backend.h"
#include "metalav1/svt_recon_ref.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace metalav1;
using Clock = std::chrono::steady_clock;

namespace {

struct Stats {
    double median = 0, p95 = 0, stddev = 0;
};

Stats stats_of(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.median = v[v.size() / 2];
    s.p95    = v[std::min(v.size() - 1, static_cast<size_t>(std::ceil(0.95 * v.size())) - 1)];
    double m = 0;
    for (double x : v) m += x;
    m /= v.size();
    double var = 0;
    for (double x : v) var += (x - m) * (x - m);
    s.stddev = std::sqrt(var / v.size());
    return s;
}

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Scenario {
    const char* name;
    std::vector<std::pair<uint32_t, double>> mix;  // (tx_size, fraction of frame area)
};

constexpr uint32_t kW = 1920, kH = 1088;

}  // namespace

int main(int argc, char** argv) {
    int iters = 15, warmup = 3;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--json") && i + 1 < argc) json_path = argv[++i];
    }
    MetalBackend gpu;
    if (!gpu.initialize()) {
        std::fprintf(stderr, "Metal init failed\n");
        return 1;
    }
    const uint32_t ncpu = std::max(1u, std::thread::hardware_concurrency());

    const Scenario scenarios[] = {
        {"all 4x4", {{0, 1.0}}},
        {"all 8x8", {{1, 1.0}}},
        {"all 16x16", {{2, 1.0}}},
        {"all 32x32", {{3, 1.0}}},
        {"all 64x64", {{4, 1.0}}},
        {"mixed (4x4 10%, 8x8 40%, 16x16 30%, 32x32 15%, 64x64 5%)", {{0, .10}, {1, .40}, {2, .30}, {3, .15}, {4, .05}}},
    };

    FILE* jf = json_path.empty() ? nullptr : std::fopen(json_path.c_str(), "w");
    if (jf) std::fprintf(jf, "{\n  \"device\": \"%s\", \"cpu_threads\": %u, \"iters\": %d, \"results\": [\n",
                         gpu.device_info().name.c_str(), ncpu, iters);
    bool first_json = true;

    std::printf("AV1 inverse transform + recon, one %ux%u luma plane | GPU: %s | CPU threads: %u | iters=%d warmup=%d\n\n",
                kW, kH, gpu.device_info().name.c_str(), ncpu, iters, warmup);
    std::printf("| Bit depth | Tx mix | Blocks | SVT NEON 1T (ms) | SVT NEON %uT (ms) | Metal kernel, interleaved (ms) | Metal wall, interleaved (ms) | Metal back-to-back kernel / wall (ms) | B2B wall vs NEON %uT | Bit-exact |\n",
                ncpu, ncpu);
    std::printf("|---|---|---:|---:|---:|---:|---:|---:|---:|---|\n");

    for (uint32_t bd : {8u, 10u}) {
        const size_t psz = bd == 8 ? 1 : 2;
        const uint32_t stride = kW + 32;
        const size_t plane = static_cast<size_t>(stride) * kH;
        for (const auto& sc : scenarios) {
            std::mt19937 rng(2024 + bd);
            // Tile the frame: assign each 64x64 SB region to one tx size by area fraction.
            std::vector<std::vector<InvTxfmBlockDesc>> per_size(19);
            std::vector<uint32_t> sb_size;
            const uint32_t sbs = (kW / 64) * (kH / 64);
            for (const auto& [tx, frac] : sc.mix)
                for (uint32_t k = 0; k < static_cast<uint32_t>(std::lround(frac * sbs)); ++k) sb_size.push_back(tx);
            while (sb_size.size() < sbs) sb_size.push_back(sc.mix.back().first);
            std::shuffle(sb_size.begin(), sb_size.end(), rng);

            uint32_t coef_total = 0;
            for (uint32_t sb = 0; sb < sbs; ++sb) {
                const uint32_t tx = sb_size[sb], w = kAv1TxW[tx], h = kAv1TxH[tx];
                const uint32_t sx = (sb % (kW / 64)) * 64, sy = (sb / (kW / 64)) * 64;
                const uint32_t sqr_up = std::max(w, h);
                for (uint32_t y = 0; y < 64; y += h)
                    for (uint32_t x = 0; x < 64; x += w) {
                        uint32_t type = 0;
                        if (sqr_up <= 8) type = rng() % 16;
                        else if (sqr_up == 16) type = rng() % 12;
                        else if (sqr_up == 32) type = (rng() % 8 == 0) ? 9 : 0;
                        per_size[tx].push_back({sx + x, sy + y, type, 0});
                    }
            }
            std::vector<InvTxfmBatch> batches;
            std::vector<InvTxfmBlockDesc> all;
            for (uint32_t tx = 0; tx < 19; ++tx) {
                if (per_size[tx].empty()) continue;
                batches.push_back({tx, static_cast<uint32_t>(all.size()), static_cast<uint32_t>(per_size[tx].size())});
                for (auto d : per_size[tx]) {
                    d.coeff_offset = coef_total;
                    coef_total += av1_tx_coeff_count(tx);
                    all.push_back(d);
                }
            }
            std::vector<uint32_t> desc_tx(all.size());
            for (const auto& b : batches)
                for (uint32_t i = 0; i < b.num_blocks; ++i) desc_tx[b.first_desc + i] = b.tx_size;

            auto coef_buf = gpu.memory_manager().acquire(static_cast<size_t>(coef_total) * 4);
            auto desc_buf = gpu.memory_manager().acquire(all.size() * sizeof(InvTxfmBlockDesc));
            auto pred_buf = gpu.memory_manager().acquire(plane * psz);
            auto dst_buf  = gpu.memory_manager().acquire(plane * psz);
            std::memcpy(desc_buf.data(), all.data(), all.size() * sizeof(InvTxfmBlockDesc));
            std::normal_distribution<double> nd(0, 1);
            std::uniform_real_distribution<double> u(0, 1);
            auto* coef = coef_buf.as<int32_t>();
            for (size_t i = 0; i < all.size(); ++i) {
                const uint32_t tx = desc_tx[i];
                const uint32_t iw = std::min(kAv1TxW[tx], 32u), ih = std::min(kAv1TxH[tx], 32u);
                for (uint32_t r = 0; r < ih; ++r)
                    for (uint32_t c = 0; c < iw; ++c) {
                        int32_t v = 0;
                        if (r + c == 0 || u(rng) < 0.3)
                            v = static_cast<int32_t>(std::lround(nd(rng) * (bd == 8 ? 600 : 2400) / (1.0 + r + c)));
                        coef[all[i].coeff_offset + r * iw + c] = v;
                    }
            }
            for (size_t i = 0; i < plane; ++i) {
                const uint32_t v = static_cast<uint32_t>(rng() % (1u << bd));
                if (bd == 8) pred_buf.as<uint8_t>()[i] = static_cast<uint8_t>(v);
                else pred_buf.as<uint16_t>()[i] = static_cast<uint16_t>(v);
            }

            std::vector<uint8_t> cpu_dst(plane * psz, 0);
            mav1_ref_setup_rtcd(1);
            auto cpu_range = [&](size_t a, size_t b) {
                for (size_t i = a; i < b; ++i) {
                    const auto& d = all[i];
                    const size_t off = static_cast<size_t>(d.y) * stride + d.x;
                    if (bd == 8)
                        mav1_ref_inv_txfm_add_u8(coef + d.coeff_offset, pred_buf.as<uint8_t>() + off, stride,
                                                 cpu_dst.data() + off, stride, desc_tx[i], d.tx_type, MAV1_REF_IMPL_SIMD);
                    else
                        mav1_ref_inv_txfm_add_u16(coef + d.coeff_offset, pred_buf.as<uint16_t>() + off, stride,
                                                  reinterpret_cast<uint16_t*>(cpu_dst.data()) + off, stride,
                                                  desc_tx[i], d.tx_type, bd, MAV1_REF_IMPL_SIMD);
                }
            };
            auto cpu_mt = [&]() {
                std::vector<std::thread> th;
                const size_t n = all.size(), per = (n + ncpu - 1) / ncpu;
                for (uint32_t t = 0; t < ncpu; ++t) {
                    const size_t a = t * per, b = std::min(n, a + per);
                    if (a < b) th.emplace_back(cpu_range, a, b);
                }
                for (auto& t : th) t.join();
            };

            // Correctness gate before timing.
            cpu_range(0, all.size());
            gpu.dispatch_inv_txfm_add(batches.data(), static_cast<uint32_t>(batches.size()), bd, coef_buf, desc_buf,
                                      pred_buf, stride, dst_buf, stride);
            bool exact = true;
            for (const auto& d : all) {
                const uint32_t tx = desc_tx[&d - all.data()];
                for (uint32_t r = 0; r < kAv1TxH[tx] && exact; ++r) {
                    const size_t off = (static_cast<size_t>(d.y) + r) * stride + d.x;
                    exact = !std::memcmp(cpu_dst.data() + off * psz, static_cast<uint8_t*>(dst_buf.data()) + off * psz,
                                         kAv1TxW[tx] * psz);
                }
                if (!exact) break;
            }

            std::vector<double> t1, tm, gk, gw;
            for (int it = 0; it < warmup + iters; ++it) {
                auto a = Clock::now();
                cpu_range(0, all.size());
                const double c1 = ms_since(a);
                a = Clock::now();
                cpu_mt();
                const double cm = ms_since(a);
                DispatchMetrics m;
                gpu.dispatch_inv_txfm_add(batches.data(), static_cast<uint32_t>(batches.size()), bd, coef_buf,
                                          desc_buf, pred_buf, stride, dst_buf, stride, &m);
                if (it >= warmup) {
                    t1.push_back(c1);
                    tm.push_back(cm);
                    gk.push_back(m.gpu_kernel_ms);
                    gw.push_back(m.wall_ms);
                }
            }
            // Steady state: GPU dispatches back to back (as inside an encoder pipeline), so the GPU is
            // not clocked down by the interleaved CPU runs above.
            std::vector<double> bk, bw;
            for (int it = 0; it < warmup + iters; ++it) {
                DispatchMetrics m;
                gpu.dispatch_inv_txfm_add(batches.data(), static_cast<uint32_t>(batches.size()), bd, coef_buf,
                                          desc_buf, pred_buf, stride, dst_buf, stride, &m);
                if (it >= warmup) {
                    bk.push_back(m.gpu_kernel_ms);
                    bw.push_back(m.wall_ms);
                }
            }
            const Stats sbk = stats_of(bk), sbw = stats_of(bw);
            const Stats s1 = stats_of(t1), sm = stats_of(tm), sk = stats_of(gk), sw = stats_of(gw);
            std::printf("| %u-bit | %s | %zu | %.3f | %.3f | %.3f (p95 %.3f) | %.3f (p95 %.3f, sd %.3f) | %.3f / %.3f | %.2fx | %s |\n",
                        bd, sc.name, all.size(), s1.median, sm.median, sk.median, sk.p95, sw.median, sw.p95, sw.stddev,
                        sbk.median, sbw.median, sm.median / sbw.median, exact ? "PASS" : "FAIL");
            if (jf) {
                std::fprintf(jf,
                             "%s    {\"bd\": %u, \"mix\": \"%s\", \"blocks\": %zu, \"neon_1t_ms\": %.4f, \"neon_mt_ms\": %.4f, "
                             "\"neon_mt_p95\": %.4f, \"gpu_kernel_ms\": %.4f, \"gpu_kernel_p95\": %.4f, \"gpu_wall_ms\": %.4f, "
                             "\"gpu_wall_p95\": %.4f, \"gpu_wall_sd\": %.4f, \"gpu_b2b_kernel_ms\": %.4f, \"gpu_b2b_wall_ms\": %.4f, \"bit_exact\": %s}",
                             first_json ? "" : ",\n", bd, sc.name, all.size(), s1.median, sm.median, sm.p95, sk.median,
                             sk.p95, sw.median, sw.p95, sw.stddev, sbk.median, sbw.median, exact ? "true" : "false");
                first_json = false;
            }
        }
    }
    if (jf) {
        std::fprintf(jf, "\n  ]\n}\n");
        std::fclose(jf);
    }
    return 0;
}
