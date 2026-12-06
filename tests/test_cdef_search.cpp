// Bit-exactness test for the exact GPU CDEF strength search (src/metal/svt_cdef_search.metal)
// against SVT-AV1's 8-bit CDEF search building blocks: svt_aom_cdef_find_dir_8bit and
// svt_cdef_filter_block_8bit[_bounded] (C reference and the NEON kernels the encoder runs), driven
// the way cdef_seg_search() drives them (frame-edge blocks through the bounded kernel, packed output,
// row sub-sampling) and measured like svt_aom_compute_cdef_dist_8bit.
// Covers random, flat, extreme (0/255, where SVT's direction costs wrap), smooth and striped content;
// frame sizes that leave partial filter blocks; random skip lists; every strength incl. 0; chroma
// strengths switched off; damping 3..6; luma row sub-sampling 1/2/4; repeated runs.
// METALAV1_CDEF_BENCH=1 also times 1080p frames.
#include "metalav1/svt_cdef_bridge.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
uint8_t svt_aom_cdef_find_dir_8bit_c(const uint8_t* img, int32_t stride, int32_t* var, int32_t coeff_shift);
uint8_t svt_aom_cdef_find_dir_8bit_neon(const uint8_t* img, int32_t stride, int32_t* var, int32_t coeff_shift);
void    svt_cdef_filter_block_8bit_c(uint8_t* dst, int32_t dstride, const uint8_t* in, int32_t pri_strength,
                                     int32_t sec_strength, int32_t dir, int32_t damping, int32_t bsize,
                                     int32_t coeff_shift, uint8_t subsampling_factor);
void    svt_cdef_filter_block_8bit_neon(uint8_t* dst, int32_t dstride, const uint8_t* in, int32_t pri_strength,
                                        int32_t sec_strength, int32_t dir, int32_t damping, int32_t bsize,
                                        int32_t coeff_shift, uint8_t subsampling_factor);
void    svt_cdef_filter_block_8bit_bounded_c(uint8_t* dst, int32_t dstride, const uint8_t* in, int32_t pri_strength,
                                             int32_t sec_strength, int32_t dir, int32_t damping, int32_t bsize,
                                             int32_t coeff_shift, uint8_t subsampling_factor, int edge_top,
                                             int edge_left, int edge_bottom, int edge_right);
void    svt_cdef_filter_block_8bit_bounded_neon(uint8_t* dst, int32_t dstride, const uint8_t* in,
                                                int32_t pri_strength, int32_t sec_strength, int32_t dir,
                                                int32_t damping, int32_t bsize, int32_t coeff_shift,
                                                uint8_t subsampling_factor, int edge_top, int edge_left,
                                                int edge_bottom, int edge_right);
}

namespace {

constexpr int kBStride = 144;  // CDEF_BSTRIDE: ALIGN_POWER_OF_TWO((1 << MAX_SB_SIZE_LOG2) + 2 * CDEF_HBORDER, 3)
constexpr int kBlock4x4 = 0, kBlock8x8 = 3;

struct Plane {
    int                  w, h, stride;
    std::vector<uint8_t> px;
    uint8_t              at(int y, int x) const { return px[(size_t)y * stride + x]; }
};

void fill(Plane& p, int regime, std::mt19937& rng) {
    std::uniform_int_distribution<int> u8(0, 255);
    const int                          flat = u8(rng);
    for (int y = 0; y < p.h; ++y) {
        for (int x = 0; x < p.stride; ++x) {
            int v;
            switch (regime) {
            case 0: v = u8(rng); break;
            case 1: v = flat; break;
            case 2: v = (u8(rng) & 1) ? 255 : 0; break;
            case 3: v = std::min(255, std::max(0, (x * 3 + y * 2) % 256 + (u8(rng) % 9) - 4)); break;
            case 4: v = ((x / 3 + y / 5) & 1) ? 200 : 40; break;
            default: v = (u8(rng) < 16) ? u8(rng) : 0; break;  // mostly black (direction costs wrap)
            }
            p.px[(size_t)y * p.stride + x] = (uint8_t)v;
        }
    }
}

Plane make_plane(int w, int h, std::mt19937& rng) {
    Plane p{w, h, w + 8 + (int)(rng() % 24), {}};
    p.px.resize((size_t)p.stride * h);
    return p;
}

// One 64x64 filter block of one plane, filtered and measured the way cdef_seg_search() does it.
struct RefResult {
    std::vector<uint32_t> sse;  // [3][ns]
    uint8_t               dir[64];
    int32_t               var[64];
};

RefResult cpu_reference(const Plane rec[3], const Plane src[3], const MetalAv1CdefFrame& f, uint32_t fbr,
                        uint32_t fbc, bool neon, std::mt19937& garbage) {
    RefResult r;
    r.sse.assign(3 * f.num_strengths, 0);
    std::memset(r.dir, 0, sizeof(r.dir));
    std::memset(r.var, 0, sizeof(r.var));
    const uint64_t mask = f.fb_mask[fbr * f.nhfb + fbc];
    const int      nvb  = (int)std::min(16u, f.mi_rows - fbr * 16);
    const int      nhb  = (int)std::min(16u, f.mi_cols - fbc * 16);
    const bool     ft = fbr == 0, fl = fbc == 0, fb = fbr + 1 >= f.nvfb, fr = fbc + 1 >= f.nhfb;

    // in8: CDEF_BSTRIDE layout, +/-2 halo copied only where SVT copies it; off-frame halo is garbage.
    std::vector<uint8_t> in8buf((size_t)kBStride * 96);
    for (auto& v : in8buf) v = (uint8_t)garbage();
    uint8_t* in8 = in8buf.data() + 8 * kBStride + 16;

    for (int b = 0; b < 64; ++b) {
        if ((mask >> b) & 1) {
            const int by = b >> 3, bx = b & 7;
            // the direction search reads the 8x8 unit only
            uint8_t   blk[8 * 8];
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 8; ++j) blk[i * 8 + j] = rec[0].at(fbr * 64 + by * 8 + i, fbc * 64 + bx * 8 + j);
            r.dir[b] = neon ? svt_aom_cdef_find_dir_8bit_neon(blk, 8, &r.var[b], 0)
                            : svt_aom_cdef_find_dir_8bit_c(blk, 8, &r.var[b], 0);
        }
    }
    uint8_t dst[64 * 64];
    for (int pli = 0; pli < 3; ++pli) {
        const int ss = pli ? 1 : 0, bs = 8 >> ss;
        const int vsize = (nvb * 4) >> ss, hsize = (nhb * 4) >> ss;
        const int t0 = ft ? 0 : 2, l0 = fl ? 0 : 2, b0 = fb ? 0 : 2, r0 = fr ? 0 : 2;
        const int oy = (int)(fbr * 64) >> ss, ox = (int)(fbc * 64) >> ss;
        for (int y = -t0; y < vsize + b0; ++y)
            for (int x = -l0; x < hsize + r0; ++x) in8[y * kBStride + x] = rec[pli].at(oy + y, ox + x);
        const int by_last = (vsize >> (3 - ss)) - 1, bx_last = (hsize >> (3 - ss)) - 1;
        const int sub     = pli ? 1 : (int)f.luma_sub;
        for (uint32_t gi = 0; gi < f.num_strengths; ++gi) {
            if (pli && !f.uv_enabled[gi]) continue;
            const int st = f.strength[gi];
            const int pri = st / 4, sec = st % 4, sec_strength = sec + (sec == 3);
            const int damping = f.damping - (pli ? 1 : 0);
            uint64_t  sse = 0;
            for (int b = 0; b < 64; ++b) {
                if (!((mask >> b) & 1)) continue;
                const int by = b >> 3, bx = b & 7;
                uint8_t*  d  = dst + b * bs * bs;  // packed like tmp_dst (dstride 0)
                const uint8_t* in = in8 + (by * bs) * kBStride + bx * bs;
                if (st == 0) {
                    for (int i = 0; i < bs; i += sub)
                        for (int j = 0; j < bs; ++j) d[i * bs + j] = in[i * kBStride + j];
                } else {
                    int t = pri;
                    if (!pli) {
                        const int v = r.var[b];
                        const int i = (v >> 6) ? std::min(31 - __builtin_clz((unsigned)(v >> 6)), 12) : 0;
                        t           = v ? (pri * (4 + i) + 8) >> 4 : 0;
                    }
                    const int bdir  = pri ? r.dir[b] : 0;
                    const int bsize = pli ? kBlock4x4 : kBlock8x8;
                    const int et = ft && by == 0, eb = fb && by == by_last, el = fl && bx == 0, er = fr && bx == bx_last;
                    if (et || eb || el || er) {
                        (neon ? svt_cdef_filter_block_8bit_bounded_neon : svt_cdef_filter_block_8bit_bounded_c)(
                            d, bs, in, t, sec_strength, bdir, damping, bsize, 0, (uint8_t)sub, et, el, eb, er);
                    } else {
                        (neon ? svt_cdef_filter_block_8bit_neon : svt_cdef_filter_block_8bit_c)(
                            d, bs, in, t, sec_strength, bdir, damping, bsize, 0, (uint8_t)sub);
                    }
                }
                for (int i = 0; i < bs; i += sub) {
                    for (int j = 0; j < bs; ++j) {
                        const int e = (int)src[pli].at(oy + by * bs + i, ox + bx * bs + j) - d[i * bs + j];
                        sse += (uint64_t)(e * e);
                    }
                }
            }
            r.sse[pli * f.num_strengths + gi] = (uint32_t)sse;
        }
    }
    return r;
}

}  // namespace

int main() {
    setenv("METALAV1_CDEF_EXACT", "1", 1);  // opt-in in the encoder
    setenv("METALAV1_CDEF_WAIT", "1", 1);
    if (!metalav1_cdef_exact_enabled()) {
        std::printf("SKIP: exact GPU CDEF unavailable (no Metal device or METALAV1_GPU=0)\n");
        return 77;
    }
    std::mt19937 rng(20261206);
    const int    sizes[][2] = {{64, 64}, {136, 72}, {200, 120}, {72, 264}, {8, 8}, {328, 192}};
    uint64_t     checked = 0, mismatches = 0;
    uint64_t     pic = 1;
    const int rounds = std::getenv("METALAV1_CDEF_BENCH_ONLY") ? 0 : 8;
    for (int round = 0; round < rounds; ++round) {
        for (int regime = 0; regime < 6; ++regime) {
            for (const auto& sz : sizes) {
                const int W = sz[0], H = sz[1];
                Plane     rec[3] = {make_plane(W, H, rng), make_plane(W / 2, H / 2, rng), make_plane(W / 2, H / 2, rng)};
                Plane     src[3] = {make_plane(W, H, rng), make_plane(W / 2, H / 2, rng), make_plane(W / 2, H / 2, rng)};
                for (int p = 0; p < 3; ++p) {
                    fill(rec[p], regime, rng);
                    fill(src[p], (regime + round) % 6, rng);
                }
                MetalAv1CdefFrame f;
                std::memset(&f, 0, sizeof(f));
                f.picture_number = pic++;
                for (int p = 0; p < 3; ++p) {
                    f.rec[p]        = rec[p].px.data();
                    f.rec_stride[p] = (uint32_t)rec[p].stride;
                    f.src[p]        = src[p].px.data();
                    f.src_stride[p] = (uint32_t)src[p].stride;
                }
                f.mi_rows = (uint32_t)H / 4;
                f.mi_cols = (uint32_t)W / 4;
                f.nvfb    = (f.mi_rows + 15) / 16;
                f.nhfb    = (f.mi_cols + 15) / 16;
                std::vector<uint64_t> masks(f.nvfb * f.nhfb);
                for (uint32_t fbr = 0; fbr < f.nvfb; ++fbr) {
                    for (uint32_t fbc = 0; fbc < f.nhfb; ++fbc) {
                        const uint32_t nvb = std::min(16u, f.mi_rows - fbr * 16), nhb = std::min(16u, f.mi_cols - fbc * 16);
                        const int      density = (int)(rng() % 5);  // 0: none .. 4: all
                        uint64_t       m       = 0;
                        for (uint32_t by = 0; by < nvb / 2; ++by)
                            for (uint32_t bx = 0; bx < nhb / 2; ++bx)
                                if ((int)(rng() % 4) < density) m |= 1ull << (by * 8 + bx);
                        masks[fbr * f.nhfb + fbc] = m;
                    }
                }
                f.fb_mask       = masks.data();
                f.num_strengths = 1 + rng() % (round == 0 ? 64 : 12);
                for (uint32_t gi = 0; gi < f.num_strengths; ++gi) {
                    f.strength[gi]   = (uint8_t)(round == 0 ? gi : rng() % 64);
                    f.uv_enabled[gi] = (rng() % 3) != 0;
                }
                f.damping  = 3 + (int)(rng() % 4);
                f.luma_sub = 1u << (rng() % 3);
                if (!metalav1_cdef_submit(&f)) {
                    std::printf("FAIL: submit rejected a valid frame (%dx%d)\n", W, H);
                    return 1;
                }
                for (int rep = 0; rep < 2; ++rep) {
                    for (uint32_t fbr = 0; fbr < f.nvfb; ++fbr) {
                        for (uint32_t fbc = 0; fbc < f.nhfb; ++fbc) {
                            MetalAv1CdefFb g;
                            if (!metalav1_cdef_fetch(f.picture_number, fbr * f.nhfb + fbc, &g)) {
                                std::printf("FAIL: fetch\n");
                                return 1;
                            }
                            const RefResult ref = cpu_reference(rec, src, f, fbr, fbc, rep == 1, rng);
                            const uint64_t  m   = masks[fbr * f.nhfb + fbc];
                            bool            bad = false;
                            for (int b = 0; b < 64; ++b)
                                if ((m >> b) & 1) bad |= g.dir[b] != ref.dir[b] || g.var[b] != ref.var[b];
                            for (uint32_t gi = 0; gi < f.num_strengths; ++gi)
                                for (int pli = 0; pli < 3; ++pli)
                                    if (pli == 0 || f.uv_enabled[gi])
                                        bad |= g.sse[pli * f.num_strengths + gi] != ref.sse[pli * f.num_strengths + gi];
                            ++checked;
                            if (bad && ++mismatches <= 10) {
                                std::printf("MISMATCH %s %dx%d regime %d fb (%u,%u) ns %u sub %u damping %d\n",
                                            rep ? "neon" : "c", W, H, regime, fbr, fbc, f.num_strengths, f.luma_sub,
                                            f.damping);
                            }
                        }
                    }
                }
                metalav1_cdef_release(f.picture_number);
            }
        }
    }

    if (const char* b = std::getenv("METALAV1_CDEF_BENCH"); b && std::atoi(b)) {
        const int W = 1920, H = 1080;
        Plane     rec[3] = {make_plane(W, H, rng), make_plane(W / 2, H / 2, rng), make_plane(W / 2, H / 2, rng)};
        Plane     src[3] = {make_plane(W, H, rng), make_plane(W / 2, H / 2, rng), make_plane(W / 2, H / 2, rng)};
        for (int p = 0; p < 3; ++p) {
            fill(rec[p], 3, rng);
            fill(src[p], 3, rng);
        }
        MetalAv1CdefFrame f;
        std::memset(&f, 0, sizeof(f));
        for (int p = 0; p < 3; ++p) {
            f.rec[p] = rec[p].px.data(), f.rec_stride[p] = (uint32_t)rec[p].stride;
            f.src[p] = src[p].px.data(), f.src_stride[p] = (uint32_t)src[p].stride;
        }
        f.mi_rows = H / 4, f.mi_cols = W / 4, f.nvfb = (f.mi_rows + 15) / 16, f.nhfb = (f.mi_cols + 15) / 16;
        std::vector<uint64_t> masks(f.nvfb * f.nhfb, ~0ull);
        f.fb_mask       = masks.data();
        f.num_strengths = 6;  // P4 (CDEF level 5): 3 first-pass strengths for all planes + 3 luma-only
        const uint8_t st[6] = {0, 20, 40, 21, 41, 61};
        for (int i = 0; i < 6; ++i) f.strength[i] = st[i], f.uv_enabled[i] = i < 3;
        f.damping  = 4;
        f.luma_sub = 1;
        std::vector<double> ms, sub_ms;
        for (int it = 0; it < 30; ++it) {
            f.picture_number = 100000 + it;
            const auto t0    = std::chrono::steady_clock::now();
            metalav1_cdef_submit(&f);
            sub_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            MetalAv1CdefFb g;
            metalav1_cdef_fetch(f.picture_number, 0, &g);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            metalav1_cdef_release(f.picture_number);
        }
        {  // throughput: 24 frames in flight, then collect
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 24; ++it) {
                f.picture_number = 200000 + it;
                metalav1_cdef_submit(&f);
            }
            for (int it = 0; it < 24; ++it) {
                MetalAv1CdefFb g;
                metalav1_cdef_fetch(200000 + it, 0, &g);
            }
            const double tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            for (int it = 0; it < 24; ++it) metalav1_cdef_release(200000 + it);
            std::printf("bench 1080p pipelined: %.3f ms/frame\n", tot / 24);
        }
        std::sort(ms.begin(), ms.end());
        std::sort(sub_ms.begin(), sub_ms.end());
        std::printf("bench 1080p, 6 strengths: submit->results median %.3f ms, p90 %.3f ms (cpu submit median %.3f ms)\n",
                    ms[ms.size() / 2], ms[ms.size() * 9 / 10], sub_ms[sub_ms.size() / 2]);
    }

    std::printf("%s: %llu filter blocks checked (GPU vs C and NEON), %llu mismatches\n", mismatches ? "FAIL" : "PASS",
                (unsigned long long)checked, (unsigned long long)mismatches);
    return mismatches ? 1 : 0;
}
