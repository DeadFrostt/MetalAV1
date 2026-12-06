#include "metalav1/cpu_kernels.h"
#include "metalav1/metal_backend.h"
#include "metalav1/scheduler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace metalav1;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct Stats {
    double median_ms = 0.0;
    double mean_ms   = 0.0;
    double min_ms    = 0.0;
    double p95_ms    = 0.0;
    double stddev_ms = 0.0;
};

Stats compute_stats(std::vector<double> samples) {
    Stats s{};
    if (samples.empty()) return s;
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    s.min_ms       = samples.front();
    s.median_ms    = (n % 2 == 1) ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
    size_t p95_idx = std::min(n - 1, static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1);
    s.p95_ms       = samples[p95_idx];
    double sum     = std::accumulate(samples.begin(), samples.end(), 0.0);
    s.mean_ms      = sum / static_cast<double>(n);
    double var     = 0.0;
    for (double v : samples) {
        double d = v - s.mean_ms;
        var += d * d;
    }
    s.stddev_ms = std::sqrt(var / static_cast<double>(n));
    return s;
}

struct BenchRecord {
    std::string category;
    std::string name;
    uint32_t    width      = 0;
    uint32_t    height     = 0;
    uint32_t    bit_depth  = 8;
    uint32_t    block_size = 16;
    uint64_t    pixel_ops  = 0;
    double      scalar_ms  = 0.0;
    double      neon_1t_ms = 0.0;
    double      neon_mt_ms = 0.0;
    double      svt_mt_ms  = 0.0;
    double      metal_wall_ms   = 0.0;
    double      metal_kernel_ms = 0.0;
    double      metal_wall_p95  = 0.0;
    double      metal_wall_std  = 0.0;
    double      hybrid_wall_ms  = 0.0;
};

void fill_frame_u8(uint8_t* dst, uint32_t w, uint32_t h, uint32_t stride, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(0, 255);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            dst[y * stride + x] = static_cast<uint8_t>(((x * 3 + y * 5) + d(rng)) & 255);
        }
    }
}

void fill_frame_u16(uint16_t* dst, uint32_t w, uint32_t h, uint32_t stride, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(0, 1023);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            dst[y * stride + x] = static_cast<uint16_t>(((x * 7 + y * 11) + d(rng)) & 1023);
        }
    }
}

template <typename Fn>
Stats bench_cpu(int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        times.push_back(elapsed_ms(t0, t1));
    }
    return compute_stats(std::move(times));
}

void print_row(const BenchRecord& r) {
    const double spd_1t  = (r.metal_wall_ms > 0.0 && r.neon_1t_ms > 0.0) ? (r.neon_1t_ms / r.metal_wall_ms) : 0.0;
    const double spd_mt  = (r.metal_wall_ms > 0.0 && r.neon_mt_ms > 0.0) ? (r.neon_mt_ms / r.metal_wall_ms) : 0.0;
    const double spd_svt = (r.metal_wall_ms > 0.0 && r.svt_mt_ms > 0.0)  ? (r.svt_mt_ms / r.metal_wall_ms)  : 0.0;
    const double gpix_gpu = (r.metal_wall_ms > 0.0) ? (static_cast<double>(r.pixel_ops) / (r.metal_wall_ms * 1e6)) : 0.0;

    std::printf("%-38s | %7.2f | %7.2f | %7.2f | %7.2f | %7.2f | %6.2fx | %6.2fx",
                r.name.c_str(), r.neon_1t_ms, r.neon_mt_ms,
                r.svt_mt_ms, r.metal_kernel_ms, r.metal_wall_ms, spd_1t, spd_mt);
    if (r.svt_mt_ms > 0.0) {
        std::printf(" | %6.2fx", spd_svt);
    } else {
        std::printf(" |     n/a");
    }
    std::printf(" | %7.1f\n", gpix_gpu);
}

void write_json(const std::string& path, const DeviceInfo& dev, uint32_t cpu_threads,
                int warmup, int iters, const std::vector<BenchRecord>& records) {
    std::ofstream out(path);
    if (!out) {
        std::fprintf(stderr, "Failed to open JSON output: %s\n", path.c_str());
        return;
    }
    out << "{\n";
    out << "  \"device\": {\n";
    out << "    \"gpu_name\": \"" << dev.name << "\",\n";
    out << "    \"simd_width\": " << dev.simd_width << ",\n";
    out << "    \"threadgroup_memory_bytes\": " << dev.threadgroup_memory_bytes << ",\n";
    out << "    \"recommended_working_set_bytes\": " << dev.recommended_working_set << ",\n";
    out << "    \"unified_memory\": " << (dev.has_unified_memory ? "true" : "false") << ",\n";
    out << "    \"cpu_threads\": " << cpu_threads << ",\n";
    out << "    \"svt_av1_linked\": " << (has_svt_av1_baseline() ? "true" : "false") << "\n";
    out << "  },\n";
    out << "  \"config\": { \"warmup\": " << warmup << ", \"iters\": " << iters << " },\n";
    out << "  \"benchmarks\": [\n";
    for (size_t i = 0; i < records.size(); ++i) {
        const auto& r = records[i];
        out << "    {\n";
        out << "      \"category\": \"" << r.category << "\",\n";
        out << "      \"name\": \"" << r.name << "\",\n";
        out << "      \"width\": " << r.width << ", \"height\": " << r.height << ",\n";
        out << "      \"bit_depth\": " << r.bit_depth << ", \"block_size\": " << r.block_size << ",\n";
        out << "      \"pixel_ops\": " << r.pixel_ops << ",\n";
        out << "      \"scalar_ms\": " << r.scalar_ms << ",\n";
        out << "      \"neon_1t_ms\": " << r.neon_1t_ms << ",\n";
        out << "      \"neon_mt_ms\": " << r.neon_mt_ms << ",\n";
        out << "      \"svt_mt_ms\": " << r.svt_mt_ms << ",\n";
        out << "      \"metal_kernel_ms\": " << r.metal_kernel_ms << ",\n";
        out << "      \"metal_wall_ms\": " << r.metal_wall_ms << ",\n";
        out << "      \"metal_wall_p95_ms\": " << r.metal_wall_p95 << ",\n";
        out << "      \"metal_wall_stddev_ms\": " << r.metal_wall_std << ",\n";
        out << "      \"hybrid_wall_ms\": " << r.hybrid_wall_ms << "\n";
        out << "    }" << (i + 1 < records.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    int warmup = 3;
    int iters  = 11;
    std::string json_path;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        }
    }

    MetalBackend gpu;
    if (!gpu.initialize()) {
        std::fprintf(stderr, "FATAL: MetalBackend initialization failed.\n");
        return 1;
    }

    const DeviceInfo dev     = gpu.device_info();
    const uint32_t   threads = std::max(1u, std::thread::hardware_concurrency());

    std::printf("=================================================================================================================\n");
    std::printf("MetalAV1 Phase 1 Benchmark Suite\n");
    std::printf("GPU: %s | SIMD=%u | TGMem=%llu KiB | Unified=%s | CPU Threads=%u | SVT-AV1 Linked=%s | Warmup=%d Iters=%d\n",
                dev.name.c_str(), dev.simd_width,
                static_cast<unsigned long long>(dev.threadgroup_memory_bytes / 1024),
                dev.has_unified_memory ? "yes" : "no",
                threads, has_svt_av1_baseline() ? "yes" : "no", warmup, iters);
    std::printf("=================================================================================================================\n");
    std::printf("%-38s | %7s | %7s | %7s | %7s | %7s | %7s | %7s | %7s | %7s\n",
                "Workload", "NEON1T", "NEONMT", "SVT-MT", "GPUKern", "GPUWall", "vs 1T", "vs MT", "vs SVT", "GPix/s");
    std::printf("-----------------------------------------------------------------------------------------------------------------\n");

    std::vector<BenchRecord> records;

    // -------------------------------------------------------------------------
    // 1. Batched SAD & SSD (1080p & 4K equivalents, 8-bit and 10-bit)
    // -------------------------------------------------------------------------
    {
        const uint32_t w = 3840, h = 2160, stride = 3840;
        auto src8  = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h);
        auto ref8  = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h);
        auto src16 = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h * sizeof(uint16_t));
        auto ref16 = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h * sizeof(uint16_t));
        fill_frame_u8(src8.as<uint8_t>(), w, h, stride, 11);
        fill_frame_u8(ref8.as<uint8_t>(), w, h, stride, 22);
        fill_frame_u16(src16.as<uint16_t>(), w, h, stride, 33);
        fill_frame_u16(ref16.as<uint16_t>(), w, h, stride, 44);

        FramePlaneViewU8  sv8{src8.as<uint8_t>(), w, h, stride};
        FramePlaneViewU8  rv8{ref8.as<uint8_t>(), w, h, stride};
        FramePlaneViewU16 sv16{src16.as<uint16_t>(), w, h, stride};
        FramePlaneViewU16 rv16{ref16.as<uint16_t>(), w, h, stride};

        const uint32_t num_pairs = 65536;
        auto pairs_buf = gpu.memory_manager().acquire(num_pairs * sizeof(BlockPairDesc));
        auto out_sad   = gpu.memory_manager().acquire(num_pairs * sizeof(uint32_t));
        auto out_ssd   = gpu.memory_manager().acquire(num_pairs * sizeof(uint64_t));
        auto* pairs    = pairs_buf.as<BlockPairDesc>();
        std::mt19937 rng(777);
        for (uint32_t i = 0; i < num_pairs; ++i) {
            uint32_t sx = (i * 16) % (w - 64);
            uint32_t sy = ((i * 16) / (w - 64) * 16) % (h - 64);
            uint32_t rx = std::min(w - 64, sx + (rng() & 15));
            uint32_t ry = std::min(h - 64, sy + (rng() & 15));
            pairs[i] = BlockPairDesc{sx, sy, rx, ry};
        }

        std::vector<uint32_t> cpu_sad(num_pairs);
        std::vector<uint64_t> cpu_ssd(num_pairs);

        auto run_sad_u8 = [&](BlockSize bs, const char* label) {
            const uint32_t B = static_cast<uint32_t>(bs);
            BenchRecord rec{};
            rec.category   = "batch_sad";
            rec.name       = label;
            rec.width      = w;
            rec.height     = h;
            rec.bit_depth  = 8;
            rec.block_size = B;
            rec.pixel_ops  = static_cast<uint64_t>(num_pairs) * B * B;

            rec.scalar_ms  = bench_cpu(1, 2, [&]() { batch_sad_scalar_u8(sv8, rv8, pairs, num_pairs, bs, cpu_sad.data()); }).median_ms;
            rec.neon_1t_ms = bench_cpu(warmup, iters, [&]() { batch_sad_neon_u8(sv8, rv8, pairs, num_pairs, bs, cpu_sad.data(), 1); }).median_ms;
            rec.neon_mt_ms = bench_cpu(warmup, iters, [&]() { batch_sad_neon_u8(sv8, rv8, pairs, num_pairs, bs, cpu_sad.data(), threads); }).median_ms;

            for (int i = 0; i < warmup; ++i)
                gpu.dispatch_sad_u8(src8, stride, ref8, stride, pairs_buf, num_pairs, bs, out_sad);
            std::vector<double> gw, gk;
            for (int i = 0; i < iters; ++i) {
                DispatchMetrics m{};
                gpu.dispatch_sad_u8(src8, stride, ref8, stride, pairs_buf, num_pairs, bs, out_sad, &m);
                gw.push_back(m.wall_ms);
                gk.push_back(m.gpu_kernel_ms);
            }
            auto ws = compute_stats(gw);
            rec.metal_wall_ms   = ws.median_ms;
            rec.metal_wall_p95  = ws.p95_ms;
            rec.metal_wall_std  = ws.stddev_ms;
            rec.metal_kernel_ms = compute_stats(gk).median_ms;
            print_row(rec);
            records.push_back(rec);
        };

        run_sad_u8(BlockSize::B16x16, "Batch SAD 64K x 16x16 (8-bit)");
        run_sad_u8(BlockSize::B64x64, "Batch SAD 64K x 64x64 (8-bit)");

        // 10-bit SAD 64K x 16x16 & 10-bit SSD 64K x 16x16
        {
            BenchRecord rec{};
            rec.category = "batch_sad"; rec.name = "Batch SAD 64K x 16x16 (10-bit)";
            rec.width = w; rec.height = h; rec.bit_depth = 10; rec.block_size = 16;
            rec.pixel_ops = static_cast<uint64_t>(num_pairs) * 256;
            rec.scalar_ms  = bench_cpu(1, 2, [&]() { batch_sad_scalar_u16(sv16, rv16, pairs, num_pairs, BlockSize::B16x16, cpu_sad.data()); }).median_ms;
            rec.neon_1t_ms = bench_cpu(warmup, iters, [&]() { batch_sad_neon_u16(sv16, rv16, pairs, num_pairs, BlockSize::B16x16, cpu_sad.data(), 1); }).median_ms;
            rec.neon_mt_ms = bench_cpu(warmup, iters, [&]() { batch_sad_neon_u16(sv16, rv16, pairs, num_pairs, BlockSize::B16x16, cpu_sad.data(), threads); }).median_ms;
            for (int i = 0; i < warmup; ++i) gpu.dispatch_sad_u16(src16, stride, ref16, stride, pairs_buf, num_pairs, BlockSize::B16x16, out_sad);
            std::vector<double> gw, gk;
            for (int i = 0; i < iters; ++i) {
                DispatchMetrics m{};
                gpu.dispatch_sad_u16(src16, stride, ref16, stride, pairs_buf, num_pairs, BlockSize::B16x16, out_sad, &m);
                gw.push_back(m.wall_ms); gk.push_back(m.gpu_kernel_ms);
            }
            auto ws = compute_stats(gw);
            rec.metal_wall_ms = ws.median_ms; rec.metal_wall_p95 = ws.p95_ms; rec.metal_wall_std = ws.stddev_ms;
            rec.metal_kernel_ms = compute_stats(gk).median_ms;
            print_row(rec); records.push_back(rec);
        }
        {
            BenchRecord rec{};
            rec.category = "batch_ssd"; rec.name = "Batch SSD 64K x 16x16 (10-bit)";
            rec.width = w; rec.height = h; rec.bit_depth = 10; rec.block_size = 16;
            rec.pixel_ops = static_cast<uint64_t>(num_pairs) * 256;
            rec.scalar_ms  = bench_cpu(1, 2, [&]() { batch_ssd_scalar_u16(sv16, rv16, pairs, num_pairs, BlockSize::B16x16, cpu_ssd.data()); }).median_ms;
            rec.neon_1t_ms = bench_cpu(warmup, iters, [&]() { batch_ssd_neon_u16(sv16, rv16, pairs, num_pairs, BlockSize::B16x16, cpu_ssd.data(), 1); }).median_ms;
            rec.neon_mt_ms = bench_cpu(warmup, iters, [&]() { batch_ssd_neon_u16(sv16, rv16, pairs, num_pairs, BlockSize::B16x16, cpu_ssd.data(), threads); }).median_ms;
            for (int i = 0; i < warmup; ++i) gpu.dispatch_ssd_u16(src16, stride, ref16, stride, pairs_buf, num_pairs, BlockSize::B16x16, out_ssd);
            std::vector<double> gw, gk;
            for (int i = 0; i < iters; ++i) {
                DispatchMetrics m{};
                gpu.dispatch_ssd_u16(src16, stride, ref16, stride, pairs_buf, num_pairs, BlockSize::B16x16, out_ssd, &m);
                gw.push_back(m.wall_ms); gk.push_back(m.gpu_kernel_ms);
            }
            auto ws = compute_stats(gw);
            rec.metal_wall_ms = ws.median_ms; rec.metal_wall_p95 = ws.p95_ms; rec.metal_wall_std = ws.stddev_ms;
            rec.metal_kernel_ms = compute_stats(gk).median_ms;
            print_row(rec); records.push_back(rec);
        }
    }

    // -------------------------------------------------------------------------
    // 2. Integer-Pel Full-Search Motion Estimation (1080p & 4K, 8-bit & 10-bit)
    // -------------------------------------------------------------------------
    auto bench_me_u8 = [&](const char* label, uint32_t w, uint32_t h, BlockSize bs, int R, bool run_hybrid) {
        const uint32_t B      = static_cast<uint32_t>(bs);
        const uint32_t stride = w;
        const uint32_t bx_cnt = w / B;
        const uint32_t by_cnt = h / B;
        const uint32_t n      = bx_cnt * by_cnt;

        auto src = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h);
        auto ref = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h);
        auto blk = gpu.memory_manager().acquire(n * sizeof(SearchBlockDesc));
        auto out = gpu.memory_manager().acquire(n * sizeof(MotionVectorResult));
        fill_frame_u8(src.as<uint8_t>(), w, h, stride, 100);
        fill_frame_u8(ref.as<uint8_t>(), w, h, stride, 200);
        auto* blks = blk.as<SearchBlockDesc>();
        for (uint32_t by = 0; by < by_cnt; ++by) {
            for (uint32_t bx = 0; bx < bx_cnt; ++bx) {
                blks[by * bx_cnt + bx] = SearchBlockDesc{bx * B, by * B, 0, 0, 0};
            }
        }

        FramePlaneViewU8 sv{src.as<uint8_t>(), w, h, stride};
        FramePlaneViewU8 rv{ref.as<uint8_t>(), w, h, stride};
        std::vector<MotionVectorResult> cpu_out(n);

        BenchRecord rec{};
        rec.category   = "me_full_u8";
        rec.name       = label;
        rec.width      = w;
        rec.height     = h;
        rec.bit_depth  = 8;
        rec.block_size = B;
        rec.pixel_ops  = static_cast<uint64_t>(n) * (2 * R + 1) * (2 * R + 1) * B * B;

        // Time NEON 1T (use fewer iters if very large so benchmark finishes quickly)
        const int it_1t = (rec.pixel_ops > 2'000'000'000ULL) ? 2 : std::min(iters, 5);
        rec.neon_1t_ms = bench_cpu(1, it_1t, [&]() {
            me_full_search_neon_u8(sv, rv, blks, n, bs, R, R, cpu_out.data(), 1);
        }).median_ms;
        rec.neon_mt_ms = bench_cpu(warmup, iters, [&]() {
            me_full_search_neon_u8(sv, rv, blks, n, bs, R, R, cpu_out.data(), threads);
        }).median_ms;
        if (has_svt_av1_baseline()) {
            rec.svt_mt_ms = bench_cpu(warmup, iters, [&]() {
                me_full_search_svt_neon_u8(sv, rv, blks, n, bs, R, R, cpu_out.data(), threads);
            }).median_ms;
        }

        for (int i = 0; i < warmup; ++i)
            gpu.dispatch_me_u8(src, w, h, stride, ref, stride, blk, n, bs, R, R, out);
        std::vector<double> gw, gk;
        for (int i = 0; i < iters; ++i) {
            DispatchMetrics m{};
            gpu.dispatch_me_u8(src, w, h, stride, ref, stride, blk, n, bs, R, R, out, &m);
            gw.push_back(m.wall_ms);
            gk.push_back(m.gpu_kernel_ms);
        }
        auto ws = compute_stats(gw);
        rec.metal_wall_ms   = ws.median_ms;
        rec.metal_wall_p95  = ws.p95_ms;
        rec.metal_wall_std  = ws.stddev_ms;
        rec.metal_kernel_ms = compute_stats(gk).median_ms;

        if (run_hybrid) {
            WorkloadScheduler sched(&gpu, threads);
            sched.set_mode(BackendMode::Hybrid);
            rec.hybrid_wall_ms = bench_cpu(warmup, iters, [&]() {
                sched.execute_me_u8(src, w, h, stride, ref, stride, blk, n, bs, R, R, out);
            }).median_ms;
        }

        print_row(rec);
        records.push_back(rec);
    };

    bench_me_u8("ME 1080p 16x16 R=8  (8-bit)",  1920, 1080, BlockSize::B16x16, 8,  false);
    bench_me_u8("ME 1080p 16x16 R=16 (8-bit)",  1920, 1080, BlockSize::B16x16, 16, true);
    bench_me_u8("ME 1080p 32x32 R=16 (8-bit)",  1920, 1080, BlockSize::B32x32, 16, false);
    bench_me_u8("ME 1080p 64x64 R=16 (8-bit)",  1920, 1080, BlockSize::B64x64, 16, false);
    bench_me_u8("ME 4K    16x16 R=16 (8-bit)",  3840, 2160, BlockSize::B16x16, 16, true);
    bench_me_u8("ME 4K    64x64 R=16 (8-bit)",  3840, 2160, BlockSize::B64x64, 16, false);

    // 10-bit ME (1080p & 4K)
    auto bench_me_u16 = [&](const char* label, uint32_t w, uint32_t h, BlockSize bs, int R) {
        const uint32_t B      = static_cast<uint32_t>(bs);
        const uint32_t stride = w;
        const uint32_t bx_cnt = w / B;
        const uint32_t by_cnt = h / B;
        const uint32_t n      = bx_cnt * by_cnt;

        auto src = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h * sizeof(uint16_t));
        auto ref = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h * sizeof(uint16_t));
        auto blk = gpu.memory_manager().acquire(n * sizeof(SearchBlockDesc));
        auto out = gpu.memory_manager().acquire(n * sizeof(MotionVectorResult));
        fill_frame_u16(src.as<uint16_t>(), w, h, stride, 300);
        fill_frame_u16(ref.as<uint16_t>(), w, h, stride, 400);
        auto* blks = blk.as<SearchBlockDesc>();
        for (uint32_t by = 0; by < by_cnt; ++by) {
            for (uint32_t bx = 0; bx < bx_cnt; ++bx) {
                blks[by * bx_cnt + bx] = SearchBlockDesc{bx * B, by * B, 0, 0, 0};
            }
        }

        FramePlaneViewU16 sv{src.as<uint16_t>(), w, h, stride};
        FramePlaneViewU16 rv{ref.as<uint16_t>(), w, h, stride};
        std::vector<MotionVectorResult> cpu_out(n);

        BenchRecord rec{};
        rec.category   = "me_full_u16";
        rec.name       = label;
        rec.width      = w;
        rec.height     = h;
        rec.bit_depth  = 10;
        rec.block_size = B;
        rec.pixel_ops  = static_cast<uint64_t>(n) * (2 * R + 1) * (2 * R + 1) * B * B;

        const int it_1t = (rec.pixel_ops > 2'000'000'000ULL) ? 2 : std::min(iters, 5);
        rec.neon_1t_ms = bench_cpu(1, it_1t, [&]() {
            me_full_search_neon_u16(sv, rv, blks, n, bs, R, R, cpu_out.data(), 1);
        }).median_ms;
        rec.neon_mt_ms = bench_cpu(warmup, iters, [&]() {
            me_full_search_neon_u16(sv, rv, blks, n, bs, R, R, cpu_out.data(), threads);
        }).median_ms;

        for (int i = 0; i < warmup; ++i)
            gpu.dispatch_me_u16(src, w, h, stride, ref, stride, blk, n, bs, R, R, out);
        std::vector<double> gw, gk;
        for (int i = 0; i < iters; ++i) {
            DispatchMetrics m{};
            gpu.dispatch_me_u16(src, w, h, stride, ref, stride, blk, n, bs, R, R, out, &m);
            gw.push_back(m.wall_ms);
            gk.push_back(m.gpu_kernel_ms);
        }
        auto ws = compute_stats(gw);
        rec.metal_wall_ms   = ws.median_ms;
        rec.metal_wall_p95  = ws.p95_ms;
        rec.metal_wall_std  = ws.stddev_ms;
        rec.metal_kernel_ms = compute_stats(gk).median_ms;
        print_row(rec);
        records.push_back(rec);
    };

    bench_me_u16("ME 1080p 16x16 R=16 (10-bit)", 1920, 1080, BlockSize::B16x16, 16);
    bench_me_u16("ME 4K    16x16 R=16 (10-bit)", 3840, 2160, BlockSize::B16x16, 16);

    // -------------------------------------------------------------------------
    // 3. SVT-AV1 Style 64x64 Multi-Partition Open-Loop ME (85 partitions / SB)
    // -------------------------------------------------------------------------
    auto bench_sb64_multip = [&](const char* label, uint32_t w, uint32_t h, int R) {
        const uint32_t stride = w;
        const uint32_t sbs_x  = w / 64;
        const uint32_t sbs_y  = h / 64;
        const uint32_t n      = sbs_x * sbs_y;

        auto src = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h);
        auto ref = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h);
        auto blk = gpu.memory_manager().acquire(n * sizeof(SearchBlockDesc));
        auto out = gpu.memory_manager().acquire(n * sizeof(Sb64MultiPartitionResult));
        fill_frame_u8(src.as<uint8_t>(), w, h, stride, 501);
        fill_frame_u8(ref.as<uint8_t>(), w, h, stride, 502);
        auto* blks = blk.as<SearchBlockDesc>();
        for (uint32_t by = 0; by < sbs_y; ++by) {
            for (uint32_t bx = 0; bx < sbs_x; ++bx) {
                blks[by * sbs_x + bx] = SearchBlockDesc{bx * 64, by * 64, 0, 0, 0};
            }
        }

        FramePlaneViewU8 sv{src.as<uint8_t>(), w, h, stride};
        FramePlaneViewU8 rv{ref.as<uint8_t>(), w, h, stride};
        std::vector<Sb64MultiPartitionResult> cpu_out(n);

        BenchRecord rec{};
        rec.category   = "me_sb64_multip";
        rec.name       = label;
        rec.width      = w;
        rec.height     = h;
        rec.bit_depth  = 8;
        rec.block_size = 64;
        rec.pixel_ops  = static_cast<uint64_t>(n) * (2 * R + 1) * (2 * R + 1) * 4096ULL;

        rec.neon_1t_ms = bench_cpu(1, 2, [&]() {
            me_sb64_multip_neon_u8(sv, rv, blks, n, R, R, cpu_out.data(), 1);
        }).median_ms;
        rec.neon_mt_ms = bench_cpu(warmup, iters, [&]() {
            me_sb64_multip_neon_u8(sv, rv, blks, n, R, R, cpu_out.data(), threads);
        }).median_ms;

        for (int i = 0; i < warmup; ++i)
            gpu.dispatch_me_sb64_multip_u8(src, w, h, stride, ref, stride, blk, n, R, R, out);
        std::vector<double> gw, gk;
        for (int i = 0; i < iters; ++i) {
            DispatchMetrics m{};
            gpu.dispatch_me_sb64_multip_u8(src, w, h, stride, ref, stride, blk, n, R, R, out, &m);
            gw.push_back(m.wall_ms);
            gk.push_back(m.gpu_kernel_ms);
        }
        auto ws = compute_stats(gw);
        rec.metal_wall_ms   = ws.median_ms;
        rec.metal_wall_p95  = ws.p95_ms;
        rec.metal_wall_std  = ws.stddev_ms;
        rec.metal_kernel_ms = compute_stats(gk).median_ms;
        print_row(rec);
        records.push_back(rec);
    };

    bench_sb64_multip("SVT-SB64 85-Part 1080p R=16 (8-bit)", 1920, 1080, 16);
    bench_sb64_multip("SVT-SB64 85-Part 4K    R=16 (8-bit)", 3840, 2160, 16);

    // -------------------------------------------------------------------------
    // 4. 2-Level Hierarchical Motion Estimation (HME ±32 eq + Fine ±4)
    // -------------------------------------------------------------------------
    auto bench_hme = [&](const char* label, uint32_t w, uint32_t h, BlockSize bs) {
        const uint32_t B      = static_cast<uint32_t>(bs);
        const uint32_t stride = w;
        const uint32_t n      = (w / B) * (h / B);

        auto src = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h);
        auto ref = gpu.memory_manager().acquire(static_cast<size_t>(stride) * h);
        auto out = gpu.memory_manager().acquire(n * sizeof(MotionVectorResult));
        fill_frame_u8(src.as<uint8_t>(), w, h, stride, 601);
        fill_frame_u8(ref.as<uint8_t>(), w, h, stride, 602);

        FramePlaneViewU8 sv{src.as<uint8_t>(), w, h, stride};
        FramePlaneViewU8 rv{ref.as<uint8_t>(), w, h, stride};
        std::vector<MotionVectorResult> cpu_out(n);

        BenchRecord rec{};
        rec.category   = "hme_2level";
        rec.name       = label;
        rec.width      = w;
        rec.height     = h;
        rec.bit_depth  = 8;
        rec.block_size = B;
        rec.pixel_ops  = static_cast<uint64_t>(n) * (33ULL * 33ULL * (B / 2) * (B / 2) + 9ULL * 9ULL * B * B);

        rec.neon_1t_ms = bench_cpu(1, 3, [&]() {
            hme_2level_neon_u8(sv, rv, bs, 16, 16, 4, 4, cpu_out.data(), 1);
        }).median_ms;
        rec.neon_mt_ms = bench_cpu(warmup, iters, [&]() {
            hme_2level_neon_u8(sv, rv, bs, 16, 16, 4, 4, cpu_out.data(), threads);
        }).median_ms;

        for (int i = 0; i < warmup; ++i)
            gpu.dispatch_hme_u8(src, w, h, stride, ref, stride, bs, 16, 16, 4, 4, out);
        std::vector<double> gw, gk;
        for (int i = 0; i < iters; ++i) {
            DispatchMetrics m{};
            gpu.dispatch_hme_u8(src, w, h, stride, ref, stride, bs, 16, 16, 4, 4, out, &m);
            gw.push_back(m.wall_ms);
            gk.push_back(m.gpu_kernel_ms);
        }
        auto ws = compute_stats(gw);
        rec.metal_wall_ms   = ws.median_ms;
        rec.metal_wall_p95  = ws.p95_ms;
        rec.metal_wall_std  = ws.stddev_ms;
        rec.metal_kernel_ms = compute_stats(gk).median_ms;
        print_row(rec);
        records.push_back(rec);
    };

    bench_hme("HME 2-Lvl 1080p 16x16 R=32eq (8-bit)", 1920, 1080, BlockSize::B16x16);
    bench_hme("HME 2-Lvl 4K    16x16 R=32eq (8-bit)", 3840, 2160, BlockSize::B16x16);

    // -------------------------------------------------------------------------
    // 5. Async Multi-Frame-In-Flight Throughput (4 frames queued back-to-back)
    // -------------------------------------------------------------------------
    {
        const uint32_t w = 1920, h = 1080, stride = 1920;
        const uint32_t B = 16;
        const uint32_t n = (w / B) * (h / B);
        const int      num_frames = 4;

        std::vector<BufferHandle> srcs, refs, outs;
        auto blk = gpu.memory_manager().acquire(n * sizeof(SearchBlockDesc));
        auto* blks = blk.as<SearchBlockDesc>();
        for (uint32_t by = 0; by < h / B; ++by) {
            for (uint32_t bx = 0; bx < w / B; ++bx) {
                blks[by * (w / B) + bx] = SearchBlockDesc{bx * B, by * B, 0, 0, 0};
            }
        }
        for (int f = 0; f < num_frames; ++f) {
            srcs.push_back(gpu.memory_manager().acquire(static_cast<size_t>(stride) * h));
            refs.push_back(gpu.memory_manager().acquire(static_cast<size_t>(stride) * h));
            outs.push_back(gpu.memory_manager().acquire(n * sizeof(MotionVectorResult)));
            fill_frame_u8(srcs.back().as<uint8_t>(), w, h, stride, 800 + f);
            fill_frame_u8(refs.back().as<uint8_t>(), w, h, stride, 900 + f);
        }

        std::vector<MotionVectorResult> cpu_out(n);
        BenchRecord rec{};
        rec.category   = "async_pipeline";
        rec.name       = "Async 4-Frame 1080p 16x16 R=16 (per-f)";
        rec.width      = w;
        rec.height     = h;
        rec.bit_depth  = 8;
        rec.block_size = 16;
        rec.pixel_ops  = static_cast<uint64_t>(n) * 33ULL * 33ULL * 256ULL;

        rec.neon_mt_ms = bench_cpu(warmup, iters, [&]() {
            for (int f = 0; f < num_frames; ++f) {
                FramePlaneViewU8 sv{srcs[f].as<uint8_t>(), w, h, stride};
                FramePlaneViewU8 rv{refs[f].as<uint8_t>(), w, h, stride};
                me_full_search_neon_u8(sv, rv, blks, n, BlockSize::B16x16, 16, 16, cpu_out.data(), threads);
            }
        }).median_ms / num_frames;

        if (has_svt_av1_baseline()) {
            rec.svt_mt_ms = bench_cpu(warmup, iters, [&]() {
                for (int f = 0; f < num_frames; ++f) {
                    FramePlaneViewU8 sv{srcs[f].as<uint8_t>(), w, h, stride};
                    FramePlaneViewU8 rv{refs[f].as<uint8_t>(), w, h, stride};
                    me_full_search_svt_neon_u8(sv, rv, blks, n, BlockSize::B16x16, 16, 16, cpu_out.data(), threads);
                }
            }).median_ms / num_frames;
        }

        auto run_async_batch = [&]() {
            std::vector<SubmissionHandle> subs;
            subs.reserve(num_frames);
            for (int f = 0; f < num_frames; ++f) {
                subs.push_back(gpu.dispatch_me_u8_async(
                    srcs[f], w, h, stride, refs[f], stride, blk, n, BlockSize::B16x16, 16, 16, outs[f]));
            }
            double total_kern = 0.0;
            for (auto& s : subs) {
                s.wait();
                total_kern += s.gpu_kernel_ms();
            }
            return total_kern / num_frames;
        };

        for (int i = 0; i < warmup; ++i) run_async_batch();
        std::vector<double> gw, gk;
        for (int i = 0; i < iters; ++i) {
            auto t0 = Clock::now();
            double km = run_async_batch();
            auto t1 = Clock::now();
            gw.push_back(elapsed_ms(t0, t1) / num_frames);
            gk.push_back(km);
        }
        auto ws = compute_stats(gw);
        rec.metal_wall_ms   = ws.median_ms;
        rec.metal_wall_p95  = ws.p95_ms;
        rec.metal_wall_std  = ws.stddev_ms;
        rec.metal_kernel_ms = compute_stats(gk).median_ms;
        print_row(rec);
        records.push_back(rec);
    }

    std::printf("-----------------------------------------------------------------------------------------------------------------\n");
    for (const auto& r : records) {
        if (r.hybrid_wall_ms > 0.0) {
            std::printf("Hybrid CPU+GPU concurrent split [%s]: %.2f ms (vs GPU-only %.2f ms, vs NEON-MT %.2f ms -> %.2fx)\n",
                        r.name.c_str(), r.hybrid_wall_ms, r.metal_wall_ms, r.neon_mt_ms,
                        r.neon_mt_ms / r.hybrid_wall_ms);
        }
    }

    auto pstats = gpu.memory_manager().stats();
    std::printf("MemoryManager Pool: allocations=%llu hits=%llu misses=%llu active=%.2f MiB idle=%.2f MiB\n",
                static_cast<unsigned long long>(pstats.allocations),
                static_cast<unsigned long long>(pstats.pool_hits),
                static_cast<unsigned long long>(pstats.pool_misses),
                static_cast<double>(pstats.active_bytes) / (1024.0 * 1024.0),
                static_cast<double>(pstats.idle_bytes) / (1024.0 * 1024.0));

    if (!json_path.empty()) {
        write_json(json_path, dev, threads, warmup, iters, records);
        std::printf("Wrote JSON results to %s\n", json_path.c_str());
    }

    return 0;
}
