// Exact GPU port of SVT-AV1's 8-bit CDEF strength search (see include/metalav1/svt_cdef_bridge.h).
//
//   cdef_find_dir_u8  : svt_aom_cdef_find_dir_c() for every listed 8x8 luma unit (one thread each).
//   cdef_search_u8    : for each (filter block, strength, plane) threadgroup, every listed unit
//                       (one thread each) is filtered exactly like svt_cdef_filter_block_8bit_c /
//                       svt_cdef_filter_block_8bit_bounded_c and its SSE against the source is
//                       summed over the rows SVT measures (compute_cdef_dist_8bit).
// Integer math throughout, so results are bit-identical to the CPU search.
#include <metal_stdlib>
using namespace metal;

struct CdefParamsGPU {
    uint  rec_off[3];
    uint  src_off[3];
    uint  stride[3];
    uint  width[3];
    uint  height[3];
    uint  mi_rows;
    uint  mi_cols;
    uint  nvfb;
    uint  nhfb;
    uint  num_strengths;
    int   damping;
    uint  luma_sub;
    uint  pad;
    uchar strength[64];
    uchar uv_enabled[64];
};

// eb_cdef_directions_padded_rc (cdef.c): index dir + 2, so dir - 2 .. dir + 2 + 1 stay in range.
constant char2 kDirRc[12][2] = {
    {char2(1, 0), char2(2, 0)},   {char2(1, 0), char2(2, -1)}, {char2(-1, 1), char2(-2, 2)},
    {char2(0, 1), char2(-1, 2)},  {char2(0, 1), char2(0, 2)},  {char2(0, 1), char2(1, 2)},
    {char2(1, 1), char2(2, 2)},   {char2(1, 0), char2(2, 1)},  {char2(1, 0), char2(2, 0)},
    {char2(1, 0), char2(2, -1)},  {char2(-1, 1), char2(-2, 2)}, {char2(0, 1), char2(-1, 2)},
};

constant int kPriTaps[2][2] = {{4, 2}, {3, 3}};
constant int kSecTaps[2][2] = {{2, 1}, {2, 1}};

static inline int msb(int v) { return 31 - (int)clz((uint)v); }

static inline int adjust_strength(int strength, int var) {
    const int i = (var >> 6) ? min(msb(var >> 6), 12) : 0;
    return var ? (strength * (4 + i) + 8) >> 4 : 0;
}

kernel void cdef_find_dir_u8(device const uchar*         arena  [[buffer(0)]],
                             constant CdefParamsGPU&     P      [[buffer(1)]],
                             device const ulong*         masks  [[buffer(2)]],
                             device uchar*               dir_out [[buffer(3)]],
                             device int*                 var_out [[buffer(4)]],
                             uint                        gid    [[thread_position_in_grid]]) {
    const uint nfb = P.nvfb * P.nhfb;
    if (gid >= nfb * 64u) return;
    const uint fb = gid >> 6, b = gid & 63u;
    if (((masks[fb] >> b) & 1ul) == 0ul) return;
    const uint fbr = fb / P.nhfb, fbc = fb - fbr * P.nhfb;
    const uint y0 = fbr * 64u + (b >> 3) * 8u, x0 = fbc * 64u + (b & 7u) * 8u;
    device const uchar* img = arena + P.rec_off[0] + y0 * P.stride[0] + x0;

    int partial[8][15];
    for (int d = 0; d < 8; ++d)
        for (int k = 0; k < 15; ++k) partial[d][k] = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            const int x = (int)img[i * P.stride[0] + j] - 128;
            partial[0][i + j] += x;
            partial[1][i + j / 2] += x;
            partial[2][i] += x;
            partial[3][3 + i - j / 2] += x;
            partial[4][7 + i - j] += x;
            partial[5][3 - i / 2 + j] += x;
            partial[6][j] += x;
            partial[7][i / 2 + j] += x;
        }
    }
    // SVT computes the costs in int32 and they can wrap on extreme blocks (e.g. all 0 or all 255);
    // unsigned arithmetic reproduces the two's-complement wrap, then compares as signed like the CPU.
    const uint div_table[9] = {0, 840, 420, 280, 210, 168, 140, 120, 105};
    uint cost[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#define SQ(v) ((uint)(v) * (uint)(v))
    for (int i = 0; i < 8; ++i) {
        cost[2] += SQ(partial[2][i]);
        cost[6] += SQ(partial[6][i]);
    }
    cost[2] *= div_table[8];
    cost[6] *= div_table[8];
    for (int i = 0; i < 7; ++i) {
        cost[0] += (SQ(partial[0][i]) + SQ(partial[0][14 - i])) * div_table[i + 1];
        cost[4] += (SQ(partial[4][i]) + SQ(partial[4][14 - i])) * div_table[i + 1];
    }
    cost[0] += SQ(partial[0][7]) * div_table[8];
    cost[4] += SQ(partial[4][7]) * div_table[8];
    for (int i = 1; i < 8; i += 2) {
        for (int j = 0; j < 5; ++j) cost[i] += SQ(partial[i][3 + j]);
        cost[i] *= div_table[8];
        for (int j = 0; j < 3; ++j) cost[i] += (SQ(partial[i][j]) + SQ(partial[i][10 - j])) * div_table[2 * j + 2];
    }
#undef SQ
    int best_cost = 0, best_dir = 0;
    for (int i = 0; i < 8; ++i) {
        if (as_type<int>(cost[i]) > best_cost) {
            best_cost = as_type<int>(cost[i]);
            best_dir  = i;
        }
    }
    dir_out[gid] = (uchar)best_dir;
    var_out[gid] = as_type<int>((uint)best_cost - cost[(best_dir + 4) & 7]) >> 10;
}

// One threadgroup per (filter block, plane). The block's recon (+/-2 halo) is staged once in
// threadgroup memory. Work item = one row of one 8x8 (luma) or 4x4 (chroma) unit; for each pixel
// the 12 taps are read once and every candidate strength is evaluated from registers (up to
// kChunk strengths per pass), so threadgroup-memory traffic does not grow with the strength count.
// Off-frame taps are replaced by the centre pixel, which is exactly what excluding them does:
// constrain(0) == 0 adds nothing and the centre never moves min/max.
constant uint kSearchThreads = 256;
constant int  kTileW         = 68;  // 64 + 2 * CDEF_HALO
#define kChunk 16

struct Taps {
    int d[12];  // tap - centre (0 for excluded taps)
    int mn, mx;
};

static inline void gather(threadgroup const uchar* tile, int ty, int tx, int i, int j, int bs, int dir, bool edge,
                          bool et, bool eb, bool el, bool er, int x, thread Taps& T) {
    T.mn = x;
    T.mx = x;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int2 pd = int2(kDirRc[dir + 2][k]), s0d = int2(kDirRc[dir + 4][k]), s2d = int2(kDirRc[dir][k]);
        const int2 o[6] = {pd, -pd, s0d, -s0d, s2d, -s2d};
#pragma unroll
        for (int q = 0; q < 6; ++q) {
            const int n = q < 2 ? k * 2 + q : 4 + k * 4 + (q - 2);
            int       p = tile[(ty + o[q].x) * kTileW + tx + o[q].y];
            if (edge) {
                const int r = i + o[q].x, c = j + o[q].y;
                p = ((et && r < 0) || (eb && r >= bs) || (el && c < 0) || (er && c >= bs)) ? x : p;
            }
            T.d[n] = p - x;
            T.mn   = min(T.mn, p);
            T.mx   = max(T.mx, p);
        }
    }
}

static inline int filter_px(thread const Taps& T, int x, int t, int pri_shift, int sec_strength, int sec_shift) {
    const int taps = t & 1;
    int       sum  = 0;
#pragma unroll
    for (int n = 0; n < 12; ++n) {
        const int d  = T.d[n], ad = abs(d);
        const int th = n < 4 ? t : sec_strength;
        const int sh = n < 4 ? pri_shift : sec_shift;
        // threshold 0 needs no special case: max(0, 0 - (ad >> sh)) == 0
        const int m  = min(ad, max(0, th - (ad >> sh)));
        const int w  = n < 4 ? kPriTaps[taps][n >> 1] : kSecTaps[taps][(n - 4) >> 2];
        sum += w * (d < 0 ? -m : m);
    }
    return clamp(x + ((8 + sum - (sum < 0 ? 1 : 0)) >> 4), T.mn, T.mx);
}

kernel void cdef_search_u8(device const uchar*     arena   [[buffer(0)]],
                           constant CdefParamsGPU& P       [[buffer(1)]],
                           device const ulong*     masks   [[buffer(2)]],
                           device const uchar*     dir_in  [[buffer(3)]],
                           device const int*       var_in  [[buffer(4)]],
                           device uint*            sse_out [[buffer(5)]],
                           uint2                   tg      [[threadgroup_position_in_grid]],
                           uint                    tid     [[thread_index_in_threadgroup]],
                           uint                    lane    [[thread_index_in_simdgroup]],
                           uint                    sg      [[simdgroup_index_in_threadgroup]]) {
    threadgroup uchar tile[kTileW * kTileW];
    threadgroup uint  partial_sum[kSearchThreads / 32][kChunk];
    const uint  fb = tg.x, pli = tg.y;
    const uint  ns = P.num_strengths;
    const ulong mask = masks[fb];
    device uint* out = sse_out + (fb * 3u + pli) * ns;
    if (mask == 0ul) {
        for (uint gi = tid; gi < ns; gi += kSearchThreads) out[gi] = 0u;
        return;
    }
    const uint fbr = fb / P.nhfb, fbc = fb - fbr * P.nhfb;
    const uint ss = pli ? 1u : 0u;
    const int  bs = 8 >> ss;  // 8x8 luma, 4x4 chroma (4:2:0)
    const int  tw = (64 >> ss) + 4;
    const int  stride = (int)P.stride[pli];
    const int  pw = (int)P.width[pli], ph = (int)P.height[pli];
    const int  oy = (int)((fbr * 64u) >> ss), ox = (int)((fbc * 64u) >> ss);
    device const uchar* rec = arena + P.rec_off[pli];
    device const uchar* src = arena + P.src_off[pli];
    for (int idx = (int)tid; idx < tw * tw; idx += (int)kSearchThreads) {
        const int r = idx / tw, c = idx - r * tw;
        const int yy = clamp(oy - 2 + r, 0, ph - 1), xx = clamp(ox - 2 + c, 0, pw - 1);
        tile[r * kTileW + c] = rec[yy * stride + xx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nvb = min(16u, P.mi_rows - fbr * 16u);
    const uint nhb = min(16u, P.mi_cols - fbc * 16u);
    const int  sub = pli ? 1 : (int)P.luma_sub;
    const int  rows_per_block = (bs + sub - 1) / sub;
    const int  n_items = 64 * rows_per_block;
    const int  damping = P.damping - (pli ? 1 : 0);

    for (uint g0 = 0; g0 < ns; g0 += kChunk) {
        uint acc[kChunk];
        bool need0 = false;  // a non-zero strength with primary 0 filters along direction 0
#pragma unroll
        for (int g = 0; g < kChunk; ++g) {
            acc[g] = 0u;
            const uint gi = g0 + (uint)g;
            if (gi < ns) need0 |= P.strength[gi] != 0 && P.strength[gi] < 4 && (pli == 0 || P.uv_enabled[gi]);
        }
        for (int item = (int)tid; item < n_items; item += (int)kSearchThreads) {
            const int b = item / rows_per_block;
            if (((mask >> b) & 1ul) == 0ul) continue;
            const int  i  = (item - b * rows_per_block) * sub;
            const int  by = b >> 3, bx = b & 7;
            const bool et = fbr == 0u && by == 0;
            const bool eb = fbr + 1u >= P.nvfb && by == (int)(nvb / 2u) - 1;
            const bool el = fbc == 0u && bx == 0;
            const bool er = fbc + 1u >= P.nhfb && bx == (int)(nhb / 2u) - 1;
            const bool edge = et || eb || el || er;
            const int  ty = 2 + by * bs + i, tx0 = 2 + bx * bs;
            const int  dir = (int)dir_in[fb * 64u + (uint)b];
            const int  var = var_in[fb * 64u + (uint)b];
            device const uchar* srow = src + (oy + by * bs + i) * stride + ox + bx * bs;
            for (int j = 0; j < bs; ++j) {
                const int x = tile[ty * kTileW + tx0 + j];
                const int s = srow[j];
                Taps      Td, T0;
                gather(tile, ty, tx0 + j, i, j, bs, dir, edge, et, eb, el, er, x, Td);
                if (need0) gather(tile, ty, tx0 + j, i, j, bs, 0, edge, et, eb, el, er, x, T0);
#pragma unroll
                for (int g = 0; g < kChunk; ++g) {
                    const uint gi = g0 + (uint)g;
                    if (gi >= ns || (pli && !P.uv_enabled[gi])) continue;
                    const int st  = P.strength[gi];
                    int       y   = x;
                    if (st != 0) {
                        const int pri = st >> 2, sec = st & 3;
                        const int sec_strength = sec + (sec == 3);
                        const int sec_shift    = sec_strength ? max(0, damping - msb(sec_strength)) : 0;
                        const int t            = pli ? pri : adjust_strength(pri, var);
                        const int pri_shift    = t ? max(0, damping - msb(t)) : 0;
                        y = pri ? filter_px(Td, x, t, pri_shift, sec_strength, sec_shift)
                                : filter_px(T0, x, t, pri_shift, sec_strength, sec_shift);
                    }
                    const int e = s - y;
                    acc[g] += (uint)(e * e);
                }
            }
        }
#pragma unroll
        for (int g = 0; g < kChunk; ++g) {
            const uint v = simd_sum(acc[g]);
            if (lane == 0) partial_sum[sg][g] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < (uint)kChunk && g0 + tid < ns) {
            uint total = 0;
            for (uint k = 0; k < kSearchThreads / 32; ++k) total += partial_sum[k][tid];
            out[g0 + tid] = total;  // 0 for chroma strengths that are switched off
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
