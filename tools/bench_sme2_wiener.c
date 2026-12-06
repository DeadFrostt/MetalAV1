#include <arm_sme.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Upstream SVT-AV1 functions linked from libSvtAv1Enc.a
void svt_av1_compute_stats_c(int32_t wiener_win, const uint8_t* dgd, const uint8_t* src,
                             int32_t h_start, int32_t h_end, int32_t v_start, int32_t v_end,
                             int32_t dgd_stride, int32_t src_stride, int64_t* M, int64_t* H);
void svt_av1_compute_stats_neon(int32_t wiener_win, const uint8_t* dgd, const uint8_t* src,
                                int32_t h_start, int32_t h_end, int32_t v_start, int32_t v_end,
                                int32_t dgd_stride, int32_t src_stride, int64_t* M, int64_t* H);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static uint8_t find_average_local(const uint8_t* src, int32_t h_start, int32_t h_end,
                                  int32_t v_start, int32_t v_end, int32_t stride) {
    uint64_t sum = 0;
    for (int32_t i = v_start; i < v_end; ++i) {
        const uint8_t* row = src + i * stride;
        for (int32_t j = h_start; j < h_end; ++j) {
            sum += row[j];
        }
    }
    const uint64_t count = (uint64_t)(v_end - v_start) * (uint64_t)(h_end - h_start);
    return count ? (uint8_t)(sum / count) : 0;
}

// SME2 streaming kernel: accumulates 10 upper-triangle 16x16 tiles of G = P * P^T
// where P has shape [64 x num_pairs*2], packed as 4 blocks of [16 features x 2 pixels] per pair!
// Processes 4 tiles simultaneously in ZA0..ZA3 per pass -> 3 passes cover all 10 upper-triangle tiles!
static void sme2_accum_10tiles(const int16_t* packed_blocks[4], int32_t num_pairs,
                               int64_t accum[10][16][16]) __arm_streaming __arm_inout("za") {
    const svbool_t pg16 = svptrue_b16();
    const svbool_t pg32 = svptrue_b32();
    int32_t tmp[16];

    // Tile mapping (10 upper-triangle blocks of 4x4):
    // Pass 0: (0,0)->t0, (0,1)->t1, (0,2)->t2, (0,3)->t3
    // Pass 1: (1,1)->t4, (1,2)->t5, (1,3)->t6, (2,2)->t7
    // Pass 2: (2,3)->t8, (3,3)->t9
    static const int pair_a[3][4] = { {0, 0, 0, 0}, {1, 1, 1, 2}, {2, 3, -1, -1} };
    static const int pair_b[3][4] = { {0, 1, 2, 3}, {1, 2, 3, 2}, {3, 3, -1, -1} };
    static const int tidx  [3][4] = { {0, 1, 2, 3}, {4, 5, 6, 7}, {8, 9, -1, -1} };

    for (int pass = 0; pass < 3; ++pass) {
        svzero_za();
        if (pass == 0) {
            const int16_t* p0 = packed_blocks[0];
            const int16_t* p1 = packed_blocks[1];
            const int16_t* p2 = packed_blocks[2];
            const int16_t* p3 = packed_blocks[3];
            for (int32_t k = 0; k < num_pairs; ++k) {
                const int32_t off = k * 32;
                svint16_t v0 = svld1_s16(pg16, p0 + off);
                svint16_t v1 = svld1_s16(pg16, p1 + off);
                svint16_t v2 = svld1_s16(pg16, p2 + off);
                svint16_t v3 = svld1_s16(pg16, p3 + off);
                svmopa_za32_s16_m(0, pg16, pg16, v0, v0);
                svmopa_za32_s16_m(1, pg16, pg16, v0, v1);
                svmopa_za32_s16_m(2, pg16, pg16, v0, v2);
                svmopa_za32_s16_m(3, pg16, pg16, v0, v3);
            }
        } else if (pass == 1) {
            const int16_t* p1 = packed_blocks[1];
            const int16_t* p2 = packed_blocks[2];
            const int16_t* p3 = packed_blocks[3];
            for (int32_t k = 0; k < num_pairs; ++k) {
                const int32_t off = k * 32;
                svint16_t v1 = svld1_s16(pg16, p1 + off);
                svint16_t v2 = svld1_s16(pg16, p2 + off);
                svint16_t v3 = svld1_s16(pg16, p3 + off);
                svmopa_za32_s16_m(0, pg16, pg16, v1, v1);
                svmopa_za32_s16_m(1, pg16, pg16, v1, v2);
                svmopa_za32_s16_m(2, pg16, pg16, v1, v3);
                svmopa_za32_s16_m(3, pg16, pg16, v2, v2);
            }
        } else {
            const int16_t* p2 = packed_blocks[2];
            const int16_t* p3 = packed_blocks[3];
            for (int32_t k = 0; k < num_pairs; ++k) {
                const int32_t off = k * 32;
                svint16_t v2 = svld1_s16(pg16, p2 + off);
                svint16_t v3 = svld1_s16(pg16, p3 + off);
                svmopa_za32_s16_m(0, pg16, pg16, v2, v3);
                svmopa_za32_s16_m(1, pg16, pg16, v3, v3);
            }
        }

        // Drain active ZA tiles into 64-bit accumulators (guaranteed zero int32 overflow!)
        const int ntiles = (pass == 2) ? 2 : 4;
        for (int t = 0; t < ntiles; ++t) {
            const int dst_t = tidx[pass][t];
            for (uint32_t row = 0; row < 16; ++row) {
                if (t == 0)      svst1_hor_za32(0, row, pg32, tmp);
                else if (t == 1) svst1_hor_za32(1, row, pg32, tmp);
                else if (t == 2) svst1_hor_za32(2, row, pg32, tmp);
                else             svst1_hor_za32(3, row, pg32, tmp);
                for (int col = 0; col < 16; ++col) {
                    accum[dst_t][row][col] += (int64_t)tmp[col];
                }
            }
        }
        (void)pair_a;
        (void)pair_b;
    }
}

__arm_new("za") static void sme2_run_batch(const int16_t* packed_blocks[4], int32_t num_pairs,
                                           int64_t accum[10][16][16]) {
    sme2_accum_10tiles(packed_blocks, num_pairs, accum);
}

// Bit-exact Apple M4 SME2 svt_av1_compute_stats for wiener_win == 7
static void svt_av1_compute_stats_sme2_win7(const uint8_t* dgd, const uint8_t* src,
                                            int32_t h_start, int32_t h_end,
                                            int32_t v_start, int32_t v_end,
                                            int32_t dgd_stride, int32_t src_stride,
                                            int64_t* M, int64_t* H) {
    const int32_t wiener_win2 = 49;
    const int16_t avg         = (int16_t)find_average_local(dgd, h_start, h_end, v_start, v_end, dgd_stride);

    int64_t accum[10][16][16];
    memset(accum, 0, sizeof(accum));

    // Process up to 2048 pixels (1024 pairs) per batch -> fits comfortably in L2, zero int32 overflow!
    enum { BATCH_PAIRS = 1024, BATCH_PIX = BATCH_PAIRS * 2 };
    int16_t blk0[BATCH_PAIRS * 32] __attribute__((aligned(64)));
    int16_t blk1[BATCH_PAIRS * 32] __attribute__((aligned(64)));
    int16_t blk2[BATCH_PAIRS * 32] __attribute__((aligned(64)));
    int16_t blk3[BATCH_PAIRS * 32] __attribute__((aligned(64)));
    const int16_t* blocks[4] = { blk0, blk1, blk2, blk3 };

    int32_t pix_in_batch = 0;

    for (int32_t i = v_start; i < v_end; ++i) {
        const uint8_t* d_rows[7];
        for (int r = 0; r < 7; ++r) {
            d_rows[r] = dgd + (i + r - 3) * dgd_stride;
        }
        const uint8_t* s_row = src + i * src_stride;

        for (int32_t j = h_start; j < h_end; ++j) {
            const int32_t pair = pix_in_batch >> 1;
            const int32_t lane = pix_in_batch & 1;
            const int32_t base = pair * 32 + lane;

            // Features 0..48 = dgd[(i + l) * dgd_stride + (j + k)] - avg (k = -3..3 outer, l = -3..3 inner)
            // Feature 49     = src[i * src_stride + j] - avg (gives M[0..48] directly!)
            int16_t feat[64];
            int idx = 0;
            for (int k = -3; k <= 3; ++k) {
                const int32_t xj = j + k;
                feat[idx++] = (int16_t)d_rows[0][xj] - avg;
                feat[idx++] = (int16_t)d_rows[1][xj] - avg;
                feat[idx++] = (int16_t)d_rows[2][xj] - avg;
                feat[idx++] = (int16_t)d_rows[3][xj] - avg;
                feat[idx++] = (int16_t)d_rows[4][xj] - avg;
                feat[idx++] = (int16_t)d_rows[5][xj] - avg;
                feat[idx++] = (int16_t)d_rows[6][xj] - avg;
            }
            feat[49] = (int16_t)s_row[j] - avg;
            for (int f = 50; f < 64; ++f) feat[f] = 0;

            for (int f = 0; f < 16; ++f) {
                blk0[base + f * 2] = feat[0  + f];
                blk1[base + f * 2] = feat[16 + f];
                blk2[base + f * 2] = feat[32 + f];
                blk3[base + f * 2] = feat[48 + f];
            }

            if (++pix_in_batch == BATCH_PIX) {
                sme2_run_batch(blocks, BATCH_PAIRS, accum);
                pix_in_batch = 0;
            }
        }
    }

    if (pix_in_batch > 0) {
        if (pix_in_batch & 1) {
            const int32_t pair = pix_in_batch >> 1;
            const int32_t base = pair * 32 + 1;
            for (int f = 0; f < 16; ++f) {
                blk0[base + f * 2] = 0;
                blk1[base + f * 2] = 0;
                blk2[base + f * 2] = 0;
                blk3[base + f * 2] = 0;
            }
            ++pix_in_batch;
        }
        sme2_run_batch(blocks, pix_in_batch >> 1, accum);
    }

    // Unpack 10 symmetric tiles into H[49*49] and M[49]
    static const int tile_map[4][4] = {
        { 0, 1, 2, 3 },
        { 1, 4, 5, 6 },
        { 2, 5, 7, 8 },
        { 3, 6, 8, 9 },
    };

    for (int r = 0; r < wiener_win2; ++r) {
        const int br = r >> 4, lr = r & 15;
        // M[r] = Gram(r, 49) -> block col 3, local col 1
        const int tm = tile_map[br][3];
        M[r] = accum[tm][lr][1];
        for (int c = r; c < wiener_win2; ++c) {
            const int bc = c >> 4, lc = c & 15;
            const int th = tile_map[br][bc];
            const int64_t val = accum[th][lr][lc];
            H[r * wiener_win2 + c] = val;
            H[c * wiener_win2 + r] = val;
        }
    }
}

int main(void) {
    const int32_t W = 256, H_px = 256, PAD = 16;
    const int32_t stride = W + 2 * PAD;
    uint8_t* src_buf = (uint8_t*)calloc((size_t)stride * (H_px + 2 * PAD), 1);
    uint8_t* dgd_buf = (uint8_t*)calloc((size_t)stride * (H_px + 2 * PAD), 1);

    srand(2026);
    for (int32_t y = 0; y < H_px + 2 * PAD; ++y) {
        for (int32_t x = 0; x < stride; ++x) {
            uint8_t v = (uint8_t)(rand() & 255);
            src_buf[y * stride + x] = v;
            int32_t dv = (int32_t)v + (rand() % 17) - 8;
            dgd_buf[y * stride + x] = (uint8_t)(dv < 0 ? 0 : (dv > 255 ? 255 : dv));
        }
    }
    const uint8_t* src = src_buf + PAD * stride + PAD;
    const uint8_t* dgd = dgd_buf + PAD * stride + PAD;

    int64_t M_c[49], H_c[49 * 49];
    int64_t M_neon[49], H_neon[49 * 49];
    int64_t M_sme[49], H_sme[49 * 49];

    svt_av1_compute_stats_c(7, dgd, src, 0, W, 0, H_px, stride, stride, M_c, H_c);
    svt_av1_compute_stats_neon(7, dgd, src, 0, W, 0, H_px, stride, stride, M_neon, H_neon);
    svt_av1_compute_stats_sme2_win7(dgd, src, 0, W, 0, H_px, stride, stride, M_sme, H_sme);

    int m_err = 0, h_err = 0;
    for (int i = 0; i < 49; ++i) if (M_c[i] != M_sme[i]) ++m_err;
    for (int i = 0; i < 49 * 49; ++i) if (H_c[i] != H_sme[i]) ++h_err;
    printf("Bit-exactness vs C reference (256x256 RU, win=7): M_err=%d H_err=%d (%s)\n",
           m_err, h_err, (m_err == 0 && h_err == 0) ? "PASS 100% BIT-EXACT!" : "FAIL");

    const int ITERS = 100;
    // Warmup
    for (int i = 0; i < 5; ++i) {
        svt_av1_compute_stats_neon(7, dgd, src, 0, W, 0, H_px, stride, stride, M_neon, H_neon);
        svt_av1_compute_stats_sme2_win7(dgd, src, 0, W, 0, H_px, stride, stride, M_sme, H_sme);
    }

    double t0 = now_ms();
    for (int i = 0; i < ITERS; ++i) {
        svt_av1_compute_stats_neon(7, dgd, src, 0, W, 0, H_px, stride, stride, M_neon, H_neon);
    }
    double neon_ms = (now_ms() - t0) / ITERS;

    double t1 = now_ms();
    for (int i = 0; i < ITERS; ++i) {
        svt_av1_compute_stats_sme2_win7(dgd, src, 0, W, 0, H_px, stride, stride, M_sme, H_sme);
    }
    double sme_ms = (now_ms() - t1) / ITERS;

    printf("Apple M4 Wiener compute_stats (256x256 RU, win=7, 1 thread):\n");
    printf("  SVT-AV1 NEON : %.4f ms/RU\n", neon_ms);
    printf("  MetalAV1 SME2: %.4f ms/RU  (Speedup: %.2fx)\n", sme_ms, neon_ms / sme_ms);

    free(src_buf);
    free(dgd_buf);
    return (m_err == 0 && h_err == 0) ? 0 : 1;
}
