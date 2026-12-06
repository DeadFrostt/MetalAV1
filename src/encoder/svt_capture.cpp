// Verification-only capture sink for real SVT-AV1 intra predictions and reconstructions.
// METALAV1_CAPTURE_DIR=<dir> enables it; METALAV1_CAPTURE_MAX caps records per kind (default 400000);
// METALAV1_CAPTURE_EVERY=N samples 1 of every N calls (spreads a bounded capture across a whole clip).
// Records are appended to <dir>/intra.bin and <dir>/recon.bin (fixed-size structs, native endian).
#include "metalav1/svt_capture.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

namespace {

struct Sink {
    std::mutex          mtx;
    FILE*               intra = nullptr;
    FILE*               recon = nullptr;
    uint64_t            max_records = 400000;
    uint64_t            every       = 1;  // METALAV1_CAPTURE_EVERY: keep 1 of every N calls per kind
    std::atomic<uint64_t> seen_intra{0}, seen_recon{0};
    std::atomic<uint64_t> n_intra{0}, n_recon{0};
    bool                enabled = false;

    Sink() {
        const char* dir = std::getenv("METALAV1_CAPTURE_DIR");
        if (!dir || !*dir) return;
        if (const char* m = std::getenv("METALAV1_CAPTURE_MAX")) max_records = std::strtoull(m, nullptr, 10);
        if (const char* m = std::getenv("METALAV1_CAPTURE_EVERY")) every = std::max<uint64_t>(1, std::strtoull(m, nullptr, 10));
        intra = std::fopen((std::string(dir) + "/intra.bin").c_str(), "wb");
        recon = std::fopen((std::string(dir) + "/recon.bin").c_str(), "wb");
        enabled = intra && recon;
    }
    ~Sink() {
        if (intra) std::fclose(intra);
        if (recon) std::fclose(recon);
        if (enabled)
            std::fprintf(stderr, "[MetalAV1 capture] intra=%llu recon=%llu records\n",
                         static_cast<unsigned long long>(n_intra.load()),
                         static_cast<unsigned long long>(n_recon.load()));
    }
};

Sink& sink() {
    static Sink s;
    return s;
}

}  // namespace

extern "C" int metalav1_capture_enabled(void) { return sink().enabled ? 1 : 0; }

extern "C" void metalav1_capture_intra(const MetalAv1IntraCapture* rec) {
    Sink& s = sink();
    if (!s.enabled || s.n_intra.load(std::memory_order_relaxed) >= s.max_records) return;
    if (s.seen_intra.fetch_add(1, std::memory_order_relaxed) % s.every) return;
    std::lock_guard<std::mutex> lk(s.mtx);
    if (s.n_intra >= s.max_records) return;
    std::fwrite(rec, sizeof(*rec), 1, s.intra);
    ++s.n_intra;
}

extern "C" void metalav1_capture_recon(const MetalAv1ReconCapture* rec) {
    Sink& s = sink();
    if (!s.enabled || s.n_recon.load(std::memory_order_relaxed) >= s.max_records) return;
    if (s.seen_recon.fetch_add(1, std::memory_order_relaxed) % s.every) return;
    std::lock_guard<std::mutex> lk(s.mtx);
    if (s.n_recon >= s.max_records) return;
    std::fwrite(rec, sizeof(*rec), 1, s.recon);
    ++s.n_recon;
}
