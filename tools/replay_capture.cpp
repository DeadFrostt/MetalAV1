// Replays real SVT-AV1 intra predictions and reconstructions (captured with METALAV1_CAPTURE_DIR,
// see include/metalav1/svt_capture.h) on the Metal kernels and requires bit-exact equality:
//   intra.bin: raw edges -> av1_intra_edge_prep -> av1_intra_dr / av1_intra_nondir  == SVT prediction
//   recon.bin: coeffs + prediction -> av1_inv_txfm_add                                == SVT reconstruction
// Usage: metalav1_replay_capture <capture_dir> [<capture_dir> ...]
#include "metalav1/metal_backend.h"
#include "metalav1/svt_capture.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace metalav1;

namespace {

constexpr const char* kTxName[19] = {"4x4",   "8x8",   "16x16", "32x32", "64x64", "4x8",  "8x4",
                                     "8x16",  "16x8",  "16x32", "32x16", "32x64", "64x32", "4x16",
                                     "16x4",  "8x32",  "32x8",  "16x64", "64x16"};
constexpr size_t kChunk = 8192;
constexpr uint32_t kSlot = 64, kCols = 32, kStride = kSlot * kCols;

struct Tally {
    uint64_t checked = 0, mismatched = 0;
};

bool is_directional(uint8_t mode) { return mode >= 1 && mode <= 8; }  // V..D67 (V/H use angle 90/180)

// ---------------------------------------------------------------- intra
void replay_intra_chunk(MetalBackend& gpu, const std::vector<MetalAv1IntraCapture>& recs,
                        std::map<std::string, Tally>& tally, int& shown) {
    const uint32_t n = static_cast<uint32_t>(recs.size());
    auto edges = gpu.memory_manager().acquire(static_cast<size_t>(n) * 2 * kIntraEdgeSide * 2);
    auto ops = gpu.memory_manager().acquire(n * sizeof(IntraEdgeOpsDesc));
    auto* e = edges.as<uint16_t>();
    std::memset(e, 0, static_cast<size_t>(n) * 2 * kIntraEdgeSide * 2);
    for (uint32_t i = 0; i < n; ++i) {
        const auto& r = recs[i];
        uint16_t* blk = e + static_cast<size_t>(i) * 2 * kIntraEdgeSide;
        for (uint32_t k = 0; k < METALAV1_CAP_EDGE_LEN; ++k) {
            blk[kIntraEdgeOrigin - 16 + k] = r.raw_above[k];
            blk[kIntraEdgeSide + kIntraEdgeOrigin - 16 + k] = r.raw_left[k];
        }
        IntraEdgeOpsDesc o{};
        o.edge_offset = i * 2 * kIntraEdgeSide;
        o.corner = r.corner;
        o.ab_le = r.ab_le;
        o.strength_above = r.strength_above;
        o.strength_left = r.strength_left;
        o.n_filt_above = r.n_filt_above;
        o.n_filt_left = r.n_filt_left;
        o.n_up_above = r.n_up_above;
        o.n_up_left = r.n_up_left;
        ops.as<IntraEdgeOpsDesc>()[i] = o;
    }
    gpu.dispatch_intra_edge_prep(n, 8, edges, ops);

    // Group by (tx_size, directional?) into batches; each block gets a 64x64 slot in the output plane.
    std::vector<IntraDrBlockDesc> dr_descs;
    std::vector<IntraBlockDesc> nd_descs;
    std::vector<uint32_t> dr_idx, nd_idx;
    std::vector<InvTxfmBatch> dr_batches, nd_batches;
    for (uint32_t tx = 0; tx < 19; ++tx) {
        const uint32_t d0 = static_cast<uint32_t>(dr_descs.size()), n0 = static_cast<uint32_t>(nd_descs.size());
        for (uint32_t i = 0; i < n; ++i) {
            const auto& r = recs[i];
            if (r.tx_size != tx) continue;
            const uint32_t slot_x = (i % kCols) * kSlot, slot_y = (i / kCols) * kSlot;
            if (is_directional(r.mode)) {
                dr_descs.push_back({slot_x, slot_y,
                                    static_cast<uint32_t>(r.p_angle) | (uint32_t(r.upsample_above) << 9) |
                                        (uint32_t(r.upsample_left) << 10),
                                    i * 2 * kIntraEdgeSide});
                dr_idx.push_back(i);
            } else {
                nd_descs.push_back({slot_x, slot_y,
                                    uint32_t(r.mode) | (uint32_t(r.dc_have_left) << 8) | (uint32_t(r.dc_have_above) << 9),
                                    i * 2 * kIntraEdgeSide});
                nd_idx.push_back(i);
            }
        }
        if (dr_descs.size() > d0) dr_batches.push_back({tx, d0, static_cast<uint32_t>(dr_descs.size()) - d0});
        if (nd_descs.size() > n0) nd_batches.push_back({tx, n0, static_cast<uint32_t>(nd_descs.size()) - n0});
    }
    const size_t plane = static_cast<size_t>(kStride) * ((n + kCols - 1) / kCols) * kSlot;
    auto dst = gpu.memory_manager().acquire(plane);
    if (!dr_descs.empty()) {
        auto d = gpu.memory_manager().acquire(dr_descs.size() * sizeof(IntraDrBlockDesc));
        std::memcpy(d.data(), dr_descs.data(), dr_descs.size() * sizeof(IntraDrBlockDesc));
        gpu.dispatch_intra_dr(dr_batches.data(), static_cast<uint32_t>(dr_batches.size()), 8, edges, d, dst, kStride);
    }
    if (!nd_descs.empty()) {
        // The non-directional kernel takes the compact layout [top_left, above[0..w-1], left[0..h-1]]
        // (no edge prep applies to these modes), so repack from the raw captured edges.
        auto compact = gpu.memory_manager().acquire(static_cast<size_t>(nd_descs.size()) * (1 + 64 + 64) * 2);
        uint16_t* c = compact.as<uint16_t>();
        for (size_t k = 0; k < nd_descs.size(); ++k) {
            const auto& r = recs[nd_idx[k]];
            const uint32_t w = kAv1TxW[r.tx_size], h = kAv1TxH[r.tx_size];
            uint16_t* dst_e = c + k * (1 + 64 + 64);
            dst_e[0] = r.raw_above[16 - 1];
            for (uint32_t x = 0; x < w; ++x) dst_e[1 + x] = r.raw_above[16 + x];
            for (uint32_t y = 0; y < h; ++y) dst_e[1 + w + y] = r.raw_left[16 + y];
            nd_descs[k].edge_offset = static_cast<uint32_t>(k * (1 + 64 + 64));
        }
        auto d = gpu.memory_manager().acquire(nd_descs.size() * sizeof(IntraBlockDesc));
        std::memcpy(d.data(), nd_descs.data(), nd_descs.size() * sizeof(IntraBlockDesc));
        gpu.dispatch_intra_pred(nd_batches.data(), static_cast<uint32_t>(nd_batches.size()), 8, compact, d, dst,
                                kStride);
    }
    const uint8_t* out = dst.as<uint8_t>();
    static const char* kModes[13] = {"DC", "V", "H", "D45", "D135", "D113", "D157", "D203", "D67", "SMOOTH",
                                     "SMOOTH_V", "SMOOTH_H", "PAETH"};
    for (uint32_t i = 0; i < n; ++i) {
        const auto& r = recs[i];
        const uint32_t w = kAv1TxW[r.tx_size], h = kAv1TxH[r.tx_size];
        const uint32_t sx = (i % kCols) * kSlot, sy = (i / kCols) * kSlot;
        bool ok = true;
        uint32_t bx = 0, by = 0;
        for (uint32_t y = 0; y < h && ok; ++y)
            for (uint32_t x = 0; x < w; ++x)
                if (out[(sy + y) * kStride + sx + x] != r.pred[y * w + x]) {
                    ok = false;
                    bx = x;
                    by = y;
                    break;
                }
        Tally& t = tally[std::string("intra ") + (r.mode < 13 ? kModes[r.mode] : "?")];
        ++t.checked;
        if (!ok) {
            ++t.mismatched;
            if (shown++ < 8)
                std::fprintf(stderr, "  MISMATCH intra %s tx=%s angle=%u ups=%u/%u ops(c%u ab%u s%u/%u f%u/%u u%u/%u) at (%u,%u): gpu=%u svt=%u\n",
                             r.mode < 13 ? kModes[r.mode] : "?", kTxName[r.tx_size], r.p_angle, r.upsample_above,
                             r.upsample_left, r.corner, r.ab_le, r.strength_above, r.strength_left, r.n_filt_above,
                             r.n_filt_left, r.n_up_above, r.n_up_left, bx, by, out[(sy + by) * kStride + sx + bx],
                             r.pred[by * w + bx]);
        }
    }
}

// ---------------------------------------------------------------- recon
void replay_recon_chunk(MetalBackend& gpu, const std::vector<MetalAv1ReconCapture>& recs,
                        std::map<std::string, Tally>& tally, int& shown) {
    const uint32_t n = static_cast<uint32_t>(recs.size());
    const size_t plane = static_cast<size_t>(kStride) * ((n + kCols - 1) / kCols) * kSlot;
    auto pred = gpu.memory_manager().acquire(plane);
    auto dst = gpu.memory_manager().acquire(plane);
    auto coef = gpu.memory_manager().acquire(static_cast<size_t>(n) * 1024 * sizeof(int32_t));
    std::vector<InvTxfmBlockDesc> descs;
    std::vector<InvTxfmBatch> batches;
    for (uint32_t i = 0; i < n; ++i) {
        const auto& r = recs[i];
        const uint32_t w = kAv1TxW[r.tx_size], h = kAv1TxH[r.tx_size];
        const uint32_t sx = (i % kCols) * kSlot, sy = (i / kCols) * kSlot;
        for (uint32_t y = 0; y < h; ++y) std::memcpy(pred.as<uint8_t>() + (sy + y) * kStride + sx, r.pred + y * w, w);
        std::memcpy(coef.as<int32_t>() + static_cast<size_t>(i) * 1024, r.coeff,
                    av1_tx_coeff_count(r.tx_size) * sizeof(int32_t));
    }
    for (uint32_t tx = 0; tx < 19; ++tx) {
        const uint32_t d0 = static_cast<uint32_t>(descs.size());
        for (uint32_t i = 0; i < n; ++i)
            if (recs[i].tx_size == tx)
                descs.push_back({(i % kCols) * kSlot, (i / kCols) * kSlot, recs[i].tx_type, i * 1024u});
        if (descs.size() > d0) batches.push_back({tx, d0, static_cast<uint32_t>(descs.size()) - d0});
    }
    auto d = gpu.memory_manager().acquire(descs.size() * sizeof(InvTxfmBlockDesc));
    std::memcpy(d.data(), descs.data(), descs.size() * sizeof(InvTxfmBlockDesc));
    gpu.dispatch_inv_txfm_add(batches.data(), static_cast<uint32_t>(batches.size()), 8, coef, d, pred, kStride, dst,
                              kStride);
    const uint8_t* out = dst.as<uint8_t>();
    for (uint32_t i = 0; i < n; ++i) {
        const auto& r = recs[i];
        const uint32_t w = kAv1TxW[r.tx_size], h = kAv1TxH[r.tx_size];
        const uint32_t sx = (i % kCols) * kSlot, sy = (i / kCols) * kSlot;
        bool ok = true;
        for (uint32_t y = 0; y < h && ok; ++y) ok = !std::memcmp(out + (sy + y) * kStride + sx, r.recon + y * w, w);
        Tally& t = tally[std::string("recon TX_") + kTxName[r.tx_size]];
        ++t.checked;
        if (!ok) {
            ++t.mismatched;
            if (shown++ < 8)
                std::fprintf(stderr, "  MISMATCH recon tx=%s type=%u eob=%u\n", kTxName[r.tx_size], r.tx_type, r.eob);
        }
    }
}

template <typename Rec, typename Fn>
void replay_file(const std::string& path, Fn fn) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        return;
    }
    std::vector<Rec> buf(kChunk);
    size_t got;
    while ((got = std::fread(buf.data(), sizeof(Rec), kChunk, f)) > 0) {
        buf.resize(got);
        fn(buf);
        buf.resize(kChunk);
    }
    std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <capture_dir> [...]\n", argv[0]);
        return 2;
    }
    MetalBackend gpu;
    if (!gpu.initialize()) return 1;
    std::map<std::string, Tally> tally;
    int shown = 0;
    for (int a = 1; a < argc; ++a) {
        const std::string dir = argv[a];
        replay_file<MetalAv1IntraCapture>(dir + "/intra.bin",
                                          [&](const std::vector<MetalAv1IntraCapture>& v) { replay_intra_chunk(gpu, v, tally, shown); });
        replay_file<MetalAv1ReconCapture>(dir + "/recon.bin",
                                          [&](const std::vector<MetalAv1ReconCapture>& v) { replay_recon_chunk(gpu, v, tally, shown); });
    }
    uint64_t total = 0, bad = 0;
    std::printf("Replay of real SVT-AV1 operations on Metal kernels (bit-exact required)\n");
    std::printf("| Operation | Checked | Mismatches |\n|---|---:|---:|\n");
    for (const auto& [k, t] : tally) {
        std::printf("| %s | %llu | %llu |\n", k.c_str(), static_cast<unsigned long long>(t.checked),
                    static_cast<unsigned long long>(t.mismatched));
        total += t.checked;
        bad += t.mismatched;
    }
    std::printf("\nTOTAL: %llu operations, %llu mismatches\n", static_cast<unsigned long long>(total),
                static_cast<unsigned long long>(bad));
    return bad == 0 ? 0 : 1;
}
