// MetalAV1 Stage 3a: GPU open-loop intra cost analysis for partition decisions.
//
// For every 64x64 superblock, for all 85 square blocks (1x64, 4x32, 16x16, 64x8 in the SVT ME
// partition layout), predict 5 AV1 intra modes (DC with availability variants, V, H, SMOOTH, PAETH)
// from SOURCE-frame neighbours (open loop) using AV1's edge-availability rules, and score each with
// the 8x8 Walsh-Hadamard SATD of the residual. Output per block: min SATD and its mode.
// The output is quantizer-independent; the CPU makes the lambda-dependent split decision at
// mode-decision time (pd/enc_dec hook) and writes it into SVT's partition tree.
//
// Layout: [0] 64x64 | [1..4] 32x32 raster | [5..20] 16x16 raster | [21..84] 8x8 raster.
#include <metal_stdlib>
using namespace metal;

struct IntraPartParams {
    uint width;
    uint height;
    uint stride;
    uint origin;  // element offset of pixel (0,0) in the padded plane
    uint sbs_x;
    uint sbs_y;
};

constant uint kParts = 85;
constant uint kModes = 5;  // 0 DC, 1 V, 2 H, 3 SMOOTH, 4 PAETH
constant uchar kModeToAv1[5] = {0, 1, 2, 9, 12};

constant uchar kSmW[128] = {
    0,   0,   255, 128, 255, 149, 85,  64,  255, 197, 146, 105, 73,  50,  37,  32,  255, 225, 196, 170, 145, 123,
    102, 84,  68,  54,  43,  33,  26,  20,  17,  16,  255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111,
    101, 92,  83,  74,  66,  59,  52,  45,  39,  34,  29,  25,  21,  17,  14,  12,  10,  9,   8,   8,   255, 248,
    240, 233, 225, 218, 210, 203, 196, 189, 182, 176, 169, 163, 156, 150, 144, 138, 133, 127, 121, 116, 111, 106,
    101, 96,  91,  86,  82,  77,  73,  69,  65,  61,  57,  54,  50,  47,  44,  41,  38,  35,  32,  29,  27,  25,
    22,  20,  18,  16,  15,  13,  12,  10,  9,   8,   7,   6,   6,   5,   5,   4,   4,   4};

static inline void level_of(uint b, thread uint& s, thread uint& bx, thread uint& by) {
    if (b == 0) { s = 64; bx = 0; by = 0; }
    else if (b < 5) { s = 32; bx = (b - 1) & 1; by = (b - 1) >> 1; }
    else if (b < 21) { s = 16; bx = (b - 5) & 3; by = (b - 5) >> 2; }
    else { s = 8; bx = (b - 21) & 7; by = (b - 21) >> 3; }
}

static inline void hadamard8(thread int* v, uint stride) {
    for (uint step = 1; step < 8; step <<= 1) {
        for (uint i = 0; i < 8; i += step << 1) {
            for (uint j = i; j < i + step; ++j) {
                const int a = v[j * stride], b = v[(j + step) * stride];
                v[j * stride] = a + b;
                v[(j + step) * stride] = a - b;
            }
        }
    }
}

kernel void svt_intra_part_costs_u8(device const uchar*     src      [[buffer(0)]],
                                    device uint*            out_satd [[buffer(1)]],
                                    device uchar*           out_mode [[buffer(2)]],
                                    constant IntraPartParams& p      [[buffer(3)]],
                                    uint tg  [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint tgs [[threads_per_threadgroup]]) {
    if (tg >= p.sbs_x * p.sbs_y) return;
    const uint sb_x = tg % p.sbs_x, sb_y = tg / p.sbs_x;
    const int  ox = int(sb_x * 64u), oy = int(sb_y * 64u);
    const int  stride = int(p.stride);
    device const uchar* base = src + p.origin;

    threadgroup int         tg_dc[kParts];
    threadgroup atomic_uint tg_acc[kParts * kModes];

    for (uint i = tid; i < kParts * kModes; i += tgs) atomic_store_explicit(&tg_acc[i], 0u, memory_order_relaxed);

    // Phase 1: DC value per block (AV1 DC / DC_TOP / DC_LEFT / DC_128 by availability).
    for (uint b = tid; b < kParts; b += tgs) {
        uint s, bx, by;
        level_of(b, s, bx, by);
        const int x0 = ox + int(bx * s), y0 = oy + int(by * s);
        const bool ha = y0 > 0, hl = x0 > 0;
        int sum = 0, cnt = 0;
        if (ha) { for (uint i = 0; i < s; ++i) sum += base[(y0 - 1) * stride + x0 + int(i)]; cnt += int(s); }
        if (hl) { for (uint i = 0; i < s; ++i) sum += base[(y0 + int(i)) * stride + x0 - 1]; cnt += int(s); }
        tg_dc[b] = cnt ? (sum + (cnt >> 1)) / cnt : 128;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: 4 levels x 5 modes x 64 8x8 tiles = 1280 tile jobs per SB.
    for (uint job = tid; job < 4u * kModes * 64u; job += tgs) {
        const uint lvl = job / (kModes * 64u);
        const uint rem = job - lvl * kModes * 64u;
        const uint mode = rem >> 6;
        const uint tile = rem & 63u;
        const uint s = 64u >> lvl;
        const uint tx = tile & 7u, ty = tile >> 3;
        const uint bx = (tx * 8u) / s, by = (ty * 8u) / s;
        const uint b = (lvl == 0 ? 0u : (lvl == 1 ? 1u : (lvl == 2 ? 5u : 21u))) + by * (64u / s) + bx;
        const int  x0 = ox + int(bx * s), y0 = oy + int(by * s);
        const bool ha = y0 > 0, hl = x0 > 0;
        // Edge accessors with AV1 build_intra_predictors() availability rules.
        const int a0 = ha ? int(base[(y0 - 1) * stride + x0]) : 0;
        const int l0 = hl ? int(base[y0 * stride + x0 - 1]) : 0;
        const int tl = (ha && hl) ? int(base[(y0 - 1) * stride + x0 - 1]) : (ha ? a0 : (hl ? l0 : 128));
        const int dc = tg_dc[b];
        int d[64];
        for (uint yy = 0; yy < 8u; ++yy) {
            const uint r = ty * 8u + yy - by * s;  // row within block
            const int  lr = hl ? int(base[(y0 + int(r)) * stride + x0 - 1]) : (ha ? a0 : 129);
            for (uint xx = 0; xx < 8u; ++xx) {
                const uint c = tx * 8u + xx - bx * s;  // col within block
                const int  ac = ha ? int(base[(y0 - 1) * stride + x0 + int(c)]) : (hl ? l0 : 127);
                int pred;
                if (mode == 0) {
                    pred = dc;
                } else if (mode == 1) {
                    pred = ac;
                } else if (mode == 2) {
                    pred = lr;
                } else if (mode == 3) {
                    const int below = hl ? int(base[(y0 + int(s) - 1) * stride + x0 - 1]) : (ha ? a0 : 129);
                    const int right = ha ? int(base[(y0 - 1) * stride + x0 + int(s) - 1]) : (hl ? l0 : 127);
                    const uint wh = kSmW[s + r], ww = kSmW[s + c];
                    pred = int((wh * uint(ac) + (256u - wh) * uint(below) + ww * uint(lr) + (256u - ww) * uint(right) +
                                256u) >> 9);
                } else {
                    const int bas = ac + lr - tl;
                    const int pl = abs(bas - lr), pt = abs(bas - ac), ptl = abs(bas - tl);
                    pred = (pl <= pt && pl <= ptl) ? lr : (pt <= ptl ? ac : tl);
                }
                d[yy * 8u + xx] = int(base[(oy + int(ty * 8u + yy)) * stride + ox + int(tx * 8u + xx)]) - pred;
            }
        }
        for (uint i = 0; i < 8u; ++i) hadamard8(d + i * 8u, 1u);
        for (uint i = 0; i < 8u; ++i) hadamard8(d + i, 8u);
        uint satd = 0;
        for (uint i = 0; i < 64u; ++i) satd += uint(abs(d[i]));
        atomic_fetch_add_explicit(&tg_acc[b * kModes + mode], (satd + 4u) >> 3, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: best mode per block.
    for (uint b = tid; b < kParts; b += tgs) {
        uint best = 0xFFFFFFFFu, bm = 0;
        for (uint m = 0; m < kModes; ++m) {
            const uint v = atomic_load_explicit(&tg_acc[b * kModes + m], memory_order_relaxed);
            if (v < best) { best = v; bm = m; }  // strict <: ties keep the lower mode index (deterministic)
        }
        out_satd[tg * kParts + b] = best;
        out_mode[tg * kParts + b] = kModeToAv1[bm];
    }
}
