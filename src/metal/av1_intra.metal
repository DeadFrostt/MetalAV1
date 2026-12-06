// MetalAV1 GPU intra prediction (Phase 6.4, part 1): AV1 non-directional predictors.
//
// Modes (AV1 PredictionMode values): DC_PRED (0, with have_left / have_above selecting
// DC / DC_TOP / DC_LEFT / DC_128), V_PRED (1), H_PRED (2), SMOOTH_PRED (9), SMOOTH_V_PRED (10),
// SMOOTH_H_PRED (11), PAETH_PRED (12). Arithmetic mirrors SVT-AV1 intra_prediction.c exactly
// (integer DC division with rounding, 8-bit smooth weights, Paeth tie order) and is verified
// bit-exact against SVT-AV1's C predictors and its shipped NEON predictors in tests/test_intra.cpp.
//
// Edges are supplied explicitly per block (like the SVT/libaom predictor functions):
//     edges[edge_offset + 0]          = top-left sample   (above[-1])
//     edges[edge_offset + 1 .. w]     = above[0 .. w-1]
//     edges[edge_offset + 1 + w ..]   = left[0 .. h-1]
// Building edges from reconstructed neighbours (availability, extension) is a separate stage.
#include <metal_stdlib>

using namespace metal;

struct IntraParams {
    uint tx_size;
    uint num_blocks;
    uint dst_stride;
    uint bd;
};

struct IntraBlock {
    uint x;
    uint y;
    uint mode;         // bits 0..7 PredictionMode, bit 8 have_left, bit 9 have_above (DC only)
    uint edge_offset;  // ushort element offset into the edge buffer
};

constant uint kFcTxSize [[function_constant(0)]];
constant bool kHasFcTx = is_function_constant_defined(kFcTxSize);

static inline uint tx_w(uint t) {
    return t == 0 ? 4 : t == 1 ? 8 : t == 2 ? 16 : t == 3 ? 32 : t == 4 ? 64 : t == 5 ? 4 : t == 6 ? 8 :
           t == 7 ? 8 : t == 8 ? 16 : t == 9 ? 16 : t == 10 ? 32 : t == 11 ? 32 : t == 12 ? 64 : t == 13 ? 4 :
           t == 14 ? 16 : t == 15 ? 8 : t == 16 ? 32 : t == 17 ? 16 : 64;
}
static inline uint tx_h(uint t) {
    return t == 0 ? 4 : t == 1 ? 8 : t == 2 ? 16 : t == 3 ? 32 : t == 4 ? 64 : t == 5 ? 8 : t == 6 ? 4 :
           t == 7 ? 16 : t == 8 ? 8 : t == 9 ? 32 : t == 10 ? 16 : t == 11 ? 64 : t == 12 ? 32 : t == 13 ? 16 :
           t == 14 ? 4 : t == 15 ? 32 : t == 16 ? 8 : t == 17 ? 64 : 16;
}

// SVT-AV1 sm_weight_arrays (quadratic smooth weights, scale 2^8), indexed [bs + i].
constant uchar kSmWeights[128] = {
    0,   0,   255, 128, 255, 149, 85,  64,  255, 197, 146, 105, 73,  50,  37,  32,  255, 225, 196, 170, 145, 123,
    102, 84,  68,  54,  43,  33,  26,  20,  17,  16,  255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111,
    101, 92,  83,  74,  66,  59,  52,  45,  39,  34,  29,  25,  21,  17,  14,  12,  10,  9,   8,   8,   255, 248,
    240, 233, 225, 218, 210, 203, 196, 189, 182, 176, 169, 163, 156, 150, 144, 138, 133, 127, 121, 116, 111, 106,
    101, 96,  91,  86,  82,  77,  73,  69,  65,  61,  57,  54,  50,  47,  44,  41,  38,  35,  32,  29,  27,  25,
    22,  20,  18,  16,  15,  13,  12,  10,  9,   8,   7,   6,   6,   5,   5,   4,   4,   4};

static inline int abs_diff(int a, int b) { return a > b ? a - b : b - a; }

template <typename Pixel>
static inline void intra_nondir_impl(device const ushort* edges, device const IntraBlock* blocks,
                                     device Pixel* dst, constant IntraParams& p, uint gid) {
    const uint tx = kHasFcTx ? kFcTxSize : p.tx_size;
    const uint w = tx_w(tx), h = tx_h(tx);
    const uint per = w * h;
    const uint bi = gid / per;
    if (bi >= p.num_blocks) return;
    const uint pix = gid - bi * per;
    const uint r = pix / w, c = pix - r * w;

    const IntraBlock blk = blocks[bi];
    device const ushort* e = edges + blk.edge_offset;
    device const ushort* above = e + 1;      // above[-1] == e[0]
    device const ushort* left  = e + 1 + w;
    const uint mode = blk.mode & 0xFF;

    int v;
    switch (mode) {
    case 0: {  // DC family
        const bool hl = (blk.mode >> 8) & 1, ha = (blk.mode >> 9) & 1;
        if (!hl && !ha) {
            v = 128 << (p.bd - 8);
        } else {
            int sum = 0, count = 0;
            if (ha) { for (uint i = 0; i < w; ++i) sum += above[i]; count += (int)w; }
            if (hl) { for (uint i = 0; i < h; ++i) sum += left[i]; count += (int)h; }
            v = (sum + (count >> 1)) / count;
        }
        break;
    }
    case 1: v = above[c]; break;
    case 2: v = left[r]; break;
    case 9: {
        const uint wh = kSmWeights[h + r], ww = kSmWeights[w + c];
        const uint s = wh * above[c] + (256u - wh) * left[h - 1] + ww * left[r] + (256u - ww) * above[w - 1];
        v = (int)((s + 256u) >> 9);
        break;
    }
    case 10: {
        const uint wh = kSmWeights[h + r];
        v = (int)((wh * above[c] + (256u - wh) * left[h - 1] + 128u) >> 8);
        break;
    }
    case 11: {
        const uint ww = kSmWeights[w + c];
        v = (int)((ww * left[r] + (256u - ww) * above[w - 1] + 128u) >> 8);
        break;
    }
    default: {  // PAETH
        const int L = left[r], T = above[c], TL = above[-1];
        const int base = T + L - TL;
        const int pl = abs_diff(base, L), pt = abs_diff(base, T), ptl = abs_diff(base, TL);
        v = (pl <= pt && pl <= ptl) ? L : (pt <= ptl ? T : TL);
        break;
    }
    }
    dst[(blk.y + r) * p.dst_stride + blk.x + c] = (Pixel)v;
}

kernel void av1_intra_nondir_u8(device const ushort*     edges  [[buffer(0)]],
                                device const IntraBlock* blocks [[buffer(1)]],
                                device uchar*            dst    [[buffer(2)]],
                                constant IntraParams&    p      [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
    intra_nondir_impl<uchar>(edges, blocks, dst, p, gid);
}

kernel void av1_intra_nondir_u16(device const ushort*     edges  [[buffer(0)]],
                                 device const IntraBlock* blocks [[buffer(1)]],
                                 device ushort*           dst    [[buffer(2)]],
                                 constant IntraParams&    p      [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
    intra_nondir_impl<ushort>(edges, blocks, dst, p, gid);
}

// ============================================================================================
// Phase 6.4 part 2: directional intra prediction (zones 1/2/3) and intra edge preparation.
//
// Edge region per block (ushort, any bit depth), MAV1_EDGE_SIDE samples per side:
//   above[i] = edges[edge_offset + MAV1_EDGE_ORIGIN + i]                       i in [-16, 272)
//   left[i]  = edges[edge_offset + MAV1_EDGE_SIDE + MAV1_EDGE_ORIGIN + i]      i in [-16, 272)
// above[-1] and left[-1] both hold the top-left sample (as in SVT/libaom edge buffers).
// Edge prep mirrors svt_aom_filter_intra_edge's order: corner filter -> above filter -> left
// filter -> above upsample -> left upsample; each primitive mirrors upstream C exactly.
// ============================================================================================
#define MAV1_EDGE_SIDE 288
#define MAV1_EDGE_ORIGIN 16

struct IntraEdgeOps {
    uint   edge_offset;
    uchar  corner;          // apply filter_intra_edge_corner
    uchar  ab_le;           // filters start at above[-ab_le] / left[-ab_le]
    uchar  strength_above;  // 0..3 (0 = none)
    uchar  strength_left;
    ushort n_filt_above;    // filter length (sz) incl. ab_le
    ushort n_filt_left;
    ushort n_up_above;      // upsample length (sz), 0 = none
    ushort n_up_left;
};

struct EdgeParams {
    uint num_blocks;
    uint bd;
};

static inline void edge_filter(device ushort* p, int sz, int strength) {
    if (strength == 0 || sz <= 1) return;
    const int k3[3][5] = {{0, 4, 8, 4, 0}, {0, 5, 6, 5, 0}, {2, 4, 4, 4, 2}};
    ushort e[129];
    for (int i = 0; i < sz; ++i) e[i] = p[i];
    const int f = strength - 1;
    for (int i = 1; i < sz; ++i) {
        int s = 0;
        for (int j = 0; j < 5; ++j) {
            int k = i - 2 + j;
            k = k < 0 ? 0 : (k > sz - 1 ? sz - 1 : k);
            s += e[k] * k3[f][j];
        }
        p[i] = (ushort)((s + 8) >> 4);
    }
}

static inline void edge_upsample(device ushort* p, int sz, int bd) {
    if (sz <= 0) return;
    ushort in[16 + 3];
    in[0] = p[-1];
    in[1] = p[-1];
    for (int i = 0; i < sz; ++i) in[i + 2] = p[i];
    in[sz + 2] = p[sz - 1];
    p[-2] = in[0];
    const int pmax = (1 << bd) - 1;
    for (int i = 0; i < sz; ++i) {
        int s = -(int)in[i] + 9 * (int)in[i + 1] + 9 * (int)in[i + 2] - (int)in[i + 3];
        s = clamp((s + 8) >> 4, 0, pmax);
        p[2 * i - 1] = (ushort)s;
        p[2 * i]     = in[i + 2];
    }
}

kernel void av1_intra_edge_prep(device ushort*             edges [[buffer(0)]],
                                device const IntraEdgeOps* ops   [[buffer(1)]],
                                constant EdgeParams&       p     [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= p.num_blocks) return;
    const IntraEdgeOps o = ops[gid];
    device ushort* above = edges + o.edge_offset + MAV1_EDGE_ORIGIN;
    device ushort* left  = edges + o.edge_offset + MAV1_EDGE_SIDE + MAV1_EDGE_ORIGIN;
    if (o.corner) {
        const int s = ((int)left[0] * 5 + (int)above[-1] * 6 + (int)above[0] * 5 + 8) >> 4;
        above[-1] = (ushort)s;
        left[-1]  = (ushort)s;
    }
    if (o.n_filt_above) edge_filter(above - o.ab_le, o.n_filt_above, o.strength_above);
    if (o.n_filt_left) edge_filter(left - o.ab_le, o.n_filt_left, o.strength_left);
    if (o.n_up_above) edge_upsample(above, o.n_up_above, (int)p.bd);
    if (o.n_up_left) edge_upsample(left, o.n_up_left, (int)p.bd);
}

struct DrBlock {
    uint x;
    uint y;
    uint angle_ups;    // bits 0..8 p_angle (1..269), bit 9 upsample_above, bit 10 upsample_left
    uint edge_offset;
};

// SVT-AV1 eb_dr_intra_derivative (index = angle).
constant ushort kDrDeriv[90] = {0,   0,   0,   1023, 0,   0,   547, 0,   0,   372, 0,  0,  0,  0,  273, 0,  0,  215,
                                0,   0,   178, 0,    0,   151, 0,   0,   132, 0,   0,  116, 0, 0,  102, 0,  0,  0,
                                90,  0,   0,   80,   0,   0,   71,  0,   0,   64,  0,  0,  57, 0,  0,   51, 0,  0,
                                45,  0,   0,   0,    40,  0,   0,   35,  0,   0,   31, 0,  0,  27, 0,   0,  23, 0,
                                0,   19,  0,   0,    15,  0,   0,   0,   0,   11,  0,  0,  7,  0,  0,   3,  0,  0};

template <typename Pixel>
static inline void intra_dr_impl(device const ushort* edges, device const DrBlock* blocks, device Pixel* dst,
                                 constant IntraParams& p, uint gid) {
    const uint tx = kHasFcTx ? kFcTxSize : p.tx_size;
    const int  w = (int)tx_w(tx), h = (int)tx_h(tx);
    const uint per = (uint)(w * h);
    const uint bi = gid / per;
    if (bi >= p.num_blocks) return;
    const uint pix = gid - bi * per;
    const int  r = (int)pix / w, c = (int)pix - r * w;
    const DrBlock blk = blocks[bi];
    device const ushort* above = edges + blk.edge_offset + MAV1_EDGE_ORIGIN;
    device const ushort* left  = edges + blk.edge_offset + MAV1_EDGE_SIDE + MAV1_EDGE_ORIGIN;
    const int angle = (int)(blk.angle_ups & 0x1FF);
    const int ua = (int)((blk.angle_ups >> 9) & 1), ul = (int)((blk.angle_ups >> 10) & 1);
    const int pmax = (1 << p.bd) - 1;
    int v;
    if (angle == 90) {
        v = above[c];
    } else if (angle == 180) {
        v = left[r];
    } else if (angle < 90) {  // zone 1
        const int dx = kDrDeriv[angle];
        const int max_base_x = (w + h - 1) << ua;
        const int x = (r + 1) * dx;
        const int base = (x >> (6 - ua)) + c * (1 << ua);
        if (base < max_base_x) {
            const int shift = ((x << ua) & 0x3F) >> 1;
            v = ((int)above[base] * (32 - shift) + (int)above[base + 1] * shift + 16) >> 5;
        } else {
            v = above[max_base_x];
        }
    } else if (angle < 180) {  // zone 2
        const int dx = kDrDeriv[180 - angle], dy = kDrDeriv[angle - 90];
        const int x = -(r + 1) * dx;
        const int base1 = (x >> (6 - ua)) + c * (1 << ua);
        if (base1 >= -(1 << ua)) {
            const int shift1 = ((x * (1 << ua)) & 0x3F) >> 1;
            v = ((int)above[base1] * (32 - shift1) + (int)above[base1 + 1] * shift1 + 16) >> 5;
        } else {
            const int y = (r << 6) - (c + 1) * dy;
            const int base2 = y >> (6 - ul);
            const int shift2 = ((y * (1 << ul)) & 0x3F) >> 1;
            v = ((int)left[base2] * (32 - shift2) + (int)left[base2 + 1] * shift2 + 16) >> 5;
        }
    } else {  // zone 3
        const int dy = kDrDeriv[270 - angle];
        const int max_base_y = (w + h - 1) << ul;
        const int y = (c + 1) * dy;
        const int base = (y >> (6 - ul)) + r * (1 << ul);
        if (base < max_base_y) {
            const int shift = ((y << ul) & 0x3F) >> 1;
            v = ((int)left[base] * (32 - shift) + (int)left[base + 1] * shift + 16) >> 5;
        } else {
            v = left[max_base_y];
        }
    }
    dst[(blk.y + (uint)r) * p.dst_stride + blk.x + (uint)c] = (Pixel)clamp(v, 0, pmax);
}

kernel void av1_intra_dr_u8(device const ushort*  edges  [[buffer(0)]],
                            device const DrBlock* blocks [[buffer(1)]],
                            device uchar*         dst    [[buffer(2)]],
                            constant IntraParams& p      [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    intra_dr_impl<uchar>(edges, blocks, dst, p, gid);
}

kernel void av1_intra_dr_u16(device const ushort*  edges  [[buffer(0)]],
                             device const DrBlock* blocks [[buffer(1)]],
                             device ushort*        dst    [[buffer(2)]],
                             constant IntraParams& p      [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    intra_dr_impl<ushort>(edges, blocks, dst, p, gid);
}
