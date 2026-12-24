// Bit-exactness of the NEON RDOQ context kernel (svt_av1_get_nz_map_contexts_2d_rows_neon,
// added by MetalAV1 and now also in upstream main) against SVT's C kernel, for every transform size, every
// row count RDOQ can ask for, and level distributions from all-zero to saturated.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "metalav1/svt_recon_ref.h"

int main() {
    mav1_ref_setup_rtcd(1);
    alignas(32) int8_t out_c[32 * 32];
    alignas(32) int8_t out_simd[32 * 32];
    std::mt19937       rng(0x5eed1234u);
    unsigned long long checked = 0, mismatches = 0;
    int                first_reported = 0;

    for (int tx_size = 0; tx_size < 32; ++tx_size) {
        int width = 0, height = 0;
        if (!mav1_ref_txb_size(tx_size, &width, &height)) break;
        std::vector<uint8_t> levels(static_cast<size_t>(width) * height);
        // pattern 0: all zero, 1: all 127 (INT8_MAX, the level clamp), 2..: random with a growing share of
        // non-zero levels and a growing magnitude (contexts saturate at level 3, so 0..4 matter most).
        for (int pattern = 0; pattern < 40; ++pattern) {
            for (auto& l : levels) {
                if (pattern == 0) l = 0;
                else if (pattern == 1) l = 127;
                else {
                    const unsigned density = 1 + (pattern % 13) * 8;           // percent non-zero
                    const unsigned max_lvl = pattern < 20 ? 4 : pattern < 30 ? 16 : 127;
                    l = (rng() % 100 < density) ? static_cast<uint8_t>(1 + rng() % max_lvl) : 0;
                }
            }
            // RDOQ passes an even row count (clamped to the block height); odd ones are checked too for
            // the widths whose kernel honours them (16 and 32; widths 4 and 8 always fill whole blocks).
            for (int rows = 1; rows <= height; ++rows) {
                if ((rows & 1) && rows != height && width < 16) continue;
                std::memset(out_c, 0x55, sizeof(out_c));
                std::memset(out_simd, 0x2a, sizeof(out_simd));
                const int d = mav1_ref_nz_ctx_2d_rows(levels.data(), tx_size, rows, out_c, out_simd);
                if (d < 0) {
                    std::printf("FAIL: invalid arguments tx_size=%d rows=%d\n", tx_size, rows);
                    return 1;
                }
                checked += static_cast<unsigned long long>(rows) * width;
                mismatches += static_cast<unsigned long long>(d);
                if (d && first_reported < 5) {
                    ++first_reported;
                    std::printf("mismatch: tx_size=%d (%dx%d) rows=%d pattern=%d: %d entries differ\n", tx_size, width,
                                height, rows, pattern, d);
                }
            }
        }
    }
    std::printf("%s: %llu contexts checked (NEON vs C), %llu mismatches\n", mismatches ? "FAIL" : "PASS", checked,
                mismatches);
    return mismatches || !checked ? 1 : 0;
}
