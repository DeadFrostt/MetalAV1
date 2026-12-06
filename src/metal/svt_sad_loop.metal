// MetalAV1 exact HME: GPU port of SVT-AV1's svt_sad_loop_kernel() (C / NEON) for the
// window searches of pre-HME and HME level 0.
//
// Each job is one call SVT-AV1 would make: a block_w x block_h source block (rows already
// sub-sampled by the caller through the strides) is compared against every position of a
// sa_w x sa_h search window whose top-left is ref_off. The result is the minimum SAD and the
// FIRST position in raster order (y, then x) that reaches it, which is exactly what the C and
// NEON kernels return (strict '<' while scanning rows top to bottom, columns left to right).
// With skip_search_line (16-wide blocks of height <= 16 only), even search rows are skipped.
//
// Jobs reference one per-frame arena buffer holding byte copies of the padded SVT planes.
// The host only submits jobs with block_w <= 16 and 2 <= block_h <= 16, and ref_stride equal to
// src_stride_raw (full SAD) or twice it (sub-sampled SAD).
//
// Implementation: the search window is staged in threadgroup memory in chunks of search rows;
// each thread scores 4 horizontally adjacent positions per item, reusing every loaded ref word.
#include <metal_stdlib>
using namespace metal;

struct SadLoopJobGPU {
    uint   src_off;         // arena offset of the source block's top-left sample
    uint   ref_off;         // arena offset of the search window's top-left sample
    uint   src_stride;      // effective source stride (already doubled for sub-sampled SAD)
    uint   ref_stride;      // effective reference stride (already doubled for sub-sampled SAD)
    uint   src_stride_raw;  // reference row step between search rows
    ushort block_w;
    ushort block_h;
    short  sa_w;
    short  sa_h;
    uint   skip_search_line;
};

struct SadLoopResultGPU {
    uint  best_sad;  // 0xFFFFFFFF if no position was evaluated
    short x;
    short y;
};

constant uint kSadLoopThreads = 64;     // 2 SIMD-groups: small footprint, several groups per GPU core
constant uint kTileBytes      = 6144;   // staged reference rows per chunk (must match the host)

kernel void svt_sad_loop_u8(device const uchar*         arena  [[buffer(0)]],
                            device const SadLoopJobGPU* jobs   [[buffer(1)]],
                            device SadLoopResultGPU*    out    [[buffer(2)]],
                            constant uint&              n_jobs [[buffer(3)]],
                            uint tg  [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    if (tg >= n_jobs) return;
    const SadLoopJobGPU j = jobs[tg];

    threadgroup half4  tg_srch[16 * 4];  // 16 rows x 16 samples as half (zero-padded to 4-sample words)
    threadgroup half   tg_ref[kTileBytes / 2];  // staged reference samples as half
    threadgroup uint2  tg_best[kSadLoopThreads / 32];

    const uint bw = j.block_w, bh = j.block_h;
    const uint sw = uint(max(int(j.sa_w), 0)), sh = uint(max(int(j.sa_h), 0));
    const uint k  = j.ref_stride / j.src_stride_raw;  // 1 (full) or 2 (sub-sampled) raw rows per block row
    const bool skip = j.skip_search_line != 0 && bw == 16 && bh <= 16;
    const uint bw4  = (bw + 3u) >> 2;                  // source words per row
    const uint groups = (sw + 3u) >> 2;                // 4-position groups per search row
    // Search rows are processed by phase p = y mod k: with sub-sampled SAD (k = 2) a position on
    // row y reads raw rows y, y+2, ..., so each phase only needs every other raw row. In "virtual"
    // rows v (raw row = p + k*v) a block row always advances one virtual row.
    const uint reach = bh;                              // virtual rows touched by one position
    // The window is processed in strips of `strip` groups; each strip's staged tile covers
    // strip*4 + bw4*4 samples (word-aligned reads) and, per chunk, the chunk's search rows plus the
    // block's reach below them.
    const uint max_tile_w = ((kTileBytes / 2u) / reach) & ~3u;
    const uint strip      = min(groups, (max_tile_w >> 2) - bw4);
    const uint tile_w     = (strip + bw4) << 2;
    const uint need_w     = sw + bw - 1u;              // window columns any position reads

    threadgroup half* srch = reinterpret_cast<threadgroup half*>(tg_srch);
    for (uint i = tid; i < 16u * 16u; i += kSadLoopThreads) {
        const uint r = i >> 4, c = i & 15u;
        srch[i] = (r < bh && c < bw) ? half(arena[j.src_off + r * j.src_stride + c]) : 0.0h;
    }

    const uint max_rows = (kTileBytes / 2u) / tile_w;
    const uint chunk    = (max_rows > reach) ? (max_rows - reach + 1u) : 1u;  // search rows per chunk

    ulong best = ~0ul;
    for (uint p = 0; p < k; ++p) {
    if (skip && k == 2u && p == 0u) continue;          // skip_search_line: every even row skipped
    const uint shv = (sh > p) ? (sh - p + k - 1u) / k : 0u;  // search rows y = p + k*v, v < shv
    for (uint g0 = 0; g0 < groups; g0 += strip) {
    const uint ng = min(strip, groups - g0);
    const uint x0 = g0 << 2;
    for (uint v0 = 0; v0 < shv; v0 += chunk) {
        const uint ny   = min(chunk, shv - v0);
        const uint rows = (ny - 1u) + reach;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Stage virtual rows [v0, v0 + rows) x columns [x0, x0 + tile_w) of the window (columns no
        // valid position reads are filled with 0 to stay in bounds).
        for (uint r = 0; r < rows; ++r) {
            device const uchar* src_row = arena + j.ref_off + (p + k * (v0 + r)) * j.src_stride_raw + x0;
            threadgroup half*   dst_row = tg_ref + r * tile_w;
            for (uint c = tid; c < tile_w; c += kSadLoopThreads)
                dst_row[c] = (x0 + c < need_w) ? half(src_row[c]) : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint item = tid; item < ny * ng; item += kSadLoopThreads) {
            const uint yy = item / ng, gl = item - yy * ng;
            const uint g  = gl;  // word offset within the staged strip
            const uint y  = p + k * (v0 + yy);
            if (skip && (y & 1u) == 0) continue;
            // Exact FP16: |s - r| <= 255 and each half lane sums at most 8 such terms per flush
            // (2 rows x <= 4 words), i.e. <= 2040 < 2048, so every partial sum is an exact integer.
            float4 f0 = 0, f1 = 0, f2 = 0, f3 = 0;
            const uint full_words = bw >> 2, tail = bw & 3u;
            const half4 m = half4(tail > 0u ? 1.0h : 0.0h, tail > 1u ? 1.0h : 0.0h, tail > 2u ? 1.0h : 0.0h, 0.0h);
            if (bw == 16u) {
                // Fast path (every full-width HME block): fully unrolled 16-sample rows.
                for (uint r0 = 0; r0 < bh; r0 += 2u) {
                    half4 h0 = 0, h1 = 0, h2 = 0, h3 = 0;
#pragma unroll
                    for (uint dr = 0; dr < 2u; ++dr) {
                        const uint r = r0 + dr;
                        if (r >= bh) break;
                        threadgroup const half4* rr = reinterpret_cast<threadgroup const half4*>(
                                                          tg_ref + (yy + r) * tile_w) + g;
                        threadgroup const half4* ss = tg_srch + r * 4u;
                        const half4 w0 = rr[0], w1 = rr[1], w2 = rr[2], w3 = rr[3], w4 = rr[4];
                        const half4 q0 = ss[0], q1 = ss[1], q2 = ss[2], q3 = ss[3];
#define MAV1_ACC(q, a, b)                               \
    h0 += abs(q - a);                                   \
    h1 += abs(q - half4(a.yzw, b.x));                   \
    h2 += abs(q - half4(a.zw, b.xy));                   \
    h3 += abs(q - half4(a.w, b.xyz));
                        MAV1_ACC(q0, w0, w1)
                        MAV1_ACC(q1, w1, w2)
                        MAV1_ACC(q2, w2, w3)
                        MAV1_ACC(q3, w3, w4)
#undef MAV1_ACC
                    }
                    f0 += float4(h0);
                    f1 += float4(h1);
                    f2 += float4(h2);
                    f3 += float4(h3);
                }
            } else
            for (uint r0 = 0; r0 < bh; r0 += 2u) {
                half4 h0 = 0, h1 = 0, h2 = 0, h3 = 0;
                const uint r_end = min(r0 + 2u, bh);
                for (uint r = r0; r < r_end; ++r) {
                    threadgroup const half4* rr = reinterpret_cast<threadgroup const half4*>(
                                                      tg_ref + (yy + r) * tile_w) + g;
                    threadgroup const half4* ss = tg_srch + r * 4u;
                    half4 a = rr[0];
                    for (uint c = 0; c < full_words; ++c) {
                        const half4 sv = ss[c];
                        const half4 b  = rr[c + 1u];
                        h0 += abs(sv - a);
                        h1 += abs(sv - half4(a.yzw, b.x));
                        h2 += abs(sv - half4(a.zw, b.xy));
                        h3 += abs(sv - half4(a.w, b.xyz));
                        a = b;
                    }
                    if (tail) {
                        // Partial last word: only the first `tail` samples belong to the block (the
                        // source is zero-padded; the mask zeroes the reference side too).
                        const half4 sv = ss[full_words];
                        const half4 b  = rr[full_words + 1u];
                        h0 += abs(sv - a * m);
                        h1 += abs(sv - half4(a.yzw, b.x) * m);
                        h2 += abs(sv - half4(a.zw, b.xy) * m);
                        h3 += abs(sv - half4(a.w, b.xyz) * m);
                    }
                }
                f0 += float4(h0);
                f1 += float4(h1);
                f2 += float4(h2);
                f3 += float4(h3);
            }
            const uint s0 = uint(f0.x + f0.y + f0.z + f0.w), s1 = uint(f1.x + f1.y + f1.z + f1.w);
            const uint s2 = uint(f2.x + f2.y + f2.z + f2.w), s3 = uint(f3.x + f3.y + f3.z + f3.w);
            const uint x  = x0 + (gl << 2);
            const uint pb = y * sw + x;
            // Keys of positions past the window's right edge are not considered.
            best = min(best, (ulong(s0) << 32) | ulong(pb));
            if (x + 1u < sw) best = min(best, (ulong(s1) << 32) | ulong(pb + 1u));
            if (x + 2u < sw) best = min(best, (ulong(s2) << 32) | ulong(pb + 2u));
            if (x + 3u < sw) best = min(best, (ulong(s3) << 32) | ulong(pb + 3u));
        }
    }
    }
    }

    // Lexicographic (sad, position) minimum: SIMD-group shuffles, then across the 2 SIMD-groups.
    uint hi = uint(best >> 32), lo = uint(best & 0xFFFFFFFFul);
    for (ushort m = 16; m > 0; m >>= 1) {
        const uint ohi = simd_shuffle_xor(hi, m), olo = simd_shuffle_xor(lo, m);
        if (ohi < hi || (ohi == hi && olo < lo)) {
            hi = ohi;
            lo = olo;
        }
    }
    if ((tid & 31u) == 0) tg_best[tid >> 5] = uint2(hi, lo);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        ulong b = ~0ul;
        for (uint i = 0; i < kSadLoopThreads / 32; ++i) b = min(b, (ulong(tg_best[i].x) << 32) | ulong(tg_best[i].y));
        SadLoopResultGPU res;
        if (b == ~0ul) {
            res.best_sad = 0xFFFFFFFFu;
            res.x = 0;
            res.y = 0;
        } else {
            const uint p = uint(b & 0xFFFFFFFFul);
            res.best_sad = uint(b >> 32);
            res.y = short(p / sw);
            res.x = short(p - (p / sw) * sw);
        }
        out[tg] = res;
    }
}
