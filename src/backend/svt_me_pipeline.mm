#import <CoreFoundation/CoreFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>
#import <VideoToolbox/VTMotionEstimationSession.h>
#import <VideoToolbox/VTMotionEstimationSessionProperties.h>
#import <dispatch/dispatch.h>
#include <mach-o/dyld.h>

#include "metalav1/command_queue.h"
#include "metalav1/memory_manager.h"
#include "metalav1/svt_me_bridge.h"
#include "metalav1/svt_hme_bridge.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct SvtHmeParamsGPU {
    uint32_t width;
    uint32_t height;
    uint32_t src_stride;
    uint32_t src_origin;
    uint32_t ref_stride;
    uint32_t ref_origin;
    int32_t  pad_border;
    uint32_t sbs_x;
    uint32_t sbs_y;
    uint32_t block_size;
    int32_t  search_rx;
    int32_t  search_ry;
    uint32_t sub_sad;
    uint32_t has_prev_mv;
    uint32_t tile_stride;
    uint32_t use_tg_ref;
};

struct SvtSb64ParamsGPU {
    uint32_t width;
    uint32_t height;
    uint32_t src_stride;
    uint32_t src_origin;
    uint32_t ref_stride;
    uint32_t ref_origin;
    int32_t  pad_border;
    uint32_t sbs_x;
    uint32_t sbs_y;
    int32_t  search_rx;
    int32_t  search_ry;
    uint32_t sub_sad;
    uint32_t has_hme_center;
    int32_t  hme_scale;
    uint32_t tile_stride;
    uint32_t use_tg_ref;
    uint32_t ref_slot;
    uint32_t num_refs;
    uint32_t ref_in_list;
    uint32_t hme_prune_pct;
};

struct TgLayout {
    uint32_t tile_stride = 0;
    uint32_t use_tg_ref  = 0;
    size_t   tg_bytes    = 0;
    uint32_t tg_threads  = 128;
};

TgLayout compute_hme_tg_layout(uint32_t B, uint32_t rows_eff, int32_t rx, int32_t ry,
                               size_t max_tg_bytes, size_t reserved_static) {
    TgLayout l{};
    const uint32_t max_sw      = static_cast<uint32_t>(2 * rx + 1);
    const uint32_t max_sh      = static_cast<uint32_t>(2 * ry + 1);
    const uint32_t max_tile_w  = (max_sw - 1u) + B;
    const uint32_t max_tile_h  = (max_sh - 1u) + B;
    const uint32_t tile_stride = ((max_tile_w + 4u) + 3u) & ~3u;

    const size_t src_bytes = static_cast<size_t>(rows_eff) * B * sizeof(uint16_t);
    const size_t ref_bytes = static_cast<size_t>(tile_stride) * max_tile_h * sizeof(uint16_t);
    const size_t budget    = (max_tg_bytes > reserved_static) ? (max_tg_bytes - reserved_static) : 16384;

    if (src_bytes + ref_bytes <= budget) {
        l.tile_stride = tile_stride;
        l.use_tg_ref  = 1;
        l.tg_bytes    = ((src_bytes + ref_bytes) + 15u) & ~size_t(15u);
    } else {
        l.tile_stride = 0;
        l.use_tg_ref  = 0;
        l.tg_bytes    = (src_bytes + 15u) & ~size_t(15u);
    }

    const uint32_t groups_x   = (max_sw + 3u) >> 2;
    const uint32_t num_groups = groups_x * max_sh;
    if (num_groups <= 32) {
        l.tg_threads = 32;
    } else if (num_groups <= 96) {
        l.tg_threads = 64;
    } else {
        l.tg_threads = 128;
    }
    return l;
}

std::string resolve_svt_metallib_path() {
    namespace fs = std::filesystem;
    if (const char* env_p = std::getenv("METALAV1_METALLIB")) {
        if (*env_p && fs::exists(env_p)) return env_p;
    }

    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    if (size > 0) {
        std::string exe_buf(size, '\0');
        if (_NSGetExecutablePath(exe_buf.data(), &size) == 0) {
            fs::path exe_dir = fs::path(exe_buf.c_str()).parent_path();
            fs::path sibling = exe_dir / "metalav1_kernels.metallib";
            if (fs::exists(sibling)) return sibling.string();
        }
    }

#ifdef METALAV1_DEFAULT_METALLIB_PATH
    if (fs::exists(METALAV1_DEFAULT_METALLIB_PATH)) {
        return METALAV1_DEFAULT_METALLIB_PATH;
    }
#endif

    if (fs::exists("metalav1_kernels.metallib")) {
        return "metalav1_kernels.metallib";
    }
    return {};
}

// Create an IOSurface-backed pure 8-bit luma (L008) CVPixelBuffer for VTMotionEstimationSession.
CVPixelBufferRef create_l008_pixel_buffer(const MetalAv1PlaneDesc& desc) {
    if (!desc.y_buffer || desc.width == 0 || desc.height == 0) return nullptr;
    NSDictionary* attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferBytesPerRowAlignmentKey : @64,
    };
    CVPixelBufferRef pb = nullptr;
    CVReturn cr = CVPixelBufferCreate(kCFAllocatorDefault, desc.width, desc.height,
                                      kCVPixelFormatType_OneComponent8,
                                      (__bridge CFDictionaryRef)attrs, &pb);
    if (cr != kCVReturnSuccess || !pb) return nullptr;

    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t* dst = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(pb));
    size_t   bpr = CVPixelBufferGetBytesPerRow(pb);
    for (uint32_t y = 0; y < desc.height; ++y) {
        std::memcpy(dst + y * bpr, desc.y_buffer + static_cast<size_t>(y) * desc.stride, desc.width);
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return pb;
}

struct CachedPlane {
    metalav1::BufferHandle buffer;
    CVPixelBufferRef       vt_luma_pb    = nullptr;  // Optional L008 IOSurface for VTMotionEstimationSession
    uint32_t               width         = 0;
    uint32_t               height        = 0;
    uint32_t               stride        = 0;
    uint32_t               border        = 0;
    uint32_t               origin_offset = 0;
    uint64_t               last_used     = 0;
    const uint8_t*         source_ptr    = nullptr;

    ~CachedPlane() {
        if (vt_luma_pb) {
            CFRelease(vt_luma_pb);
            vt_luma_pb = nullptr;
        }
    }
};

struct SvtBrainParamsGPU {
    uint32_t width;
    uint32_t height;
    uint32_t src_stride;
    uint32_t src_origin;
    uint32_t ref0_stride;
    uint32_t ref0_origin;
    int32_t  ref0_pad;
    uint32_t sbs_x;
    uint32_t sbs_y;
    uint32_t num_refs;
};

struct FrameBrainEntry {
    uint32_t                    sbs_x     = 0;
    uint32_t                    sbs_y     = 0;
    uint64_t                    last_used = 0;
    std::vector<MetalAv1SbBrain> sbs;
};

struct FrameSlot {
    uint64_t picture_number = 0;
    uint32_t sbs_x          = 0;
    uint32_t sbs_y          = 0;
    uint32_t num_sbs        = 0;
    uint32_t num_refs       = 0;

    int8_t ref_map[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST];

    std::vector<std::shared_ptr<CachedPlane>> retained_planes;
    std::vector<metalav1::BufferHandle>       scratch_buffers;

    metalav1::BufferHandle out_sads;
    metalav1::BufferHandle out_mvs;
    metalav1::BufferHandle out_meta;
    metalav1::BufferHandle out_brain;

    metalav1::SubmissionHandle submission;
    std::mutex                 wait_mtx;
    std::condition_variable    submit_cv;
    bool                       submitted = false;
    bool                       failed    = false;
    std::atomic<bool>          ready{false};
    std::atomic<bool>          retired{false};

    FrameSlot() {
        std::memset(ref_map, -1, sizeof(ref_map));
    }
};

struct TlMeSlotCache {
    static constexpr size_t kCap = 4;
    struct Entry {
        const void*                owner = nullptr;
        uint64_t                   pic   = ~0ull;
        std::shared_ptr<FrameSlot> slot;
    };
    Entry  entries[kCap];
    size_t next = 0;

    FrameSlot* find(const void* owner, uint64_t pic) {
        for (auto& e : entries) {
            if (e.owner == owner && e.pic == pic && e.slot) {
                if (!e.slot->retired.load(std::memory_order_acquire)) {
                    return e.slot.get();
                }
                e.slot.reset();
                e.owner = nullptr;
                return nullptr;
            }
        }
        return nullptr;
    }

    FrameSlot* insert(const void* owner, uint64_t pic, std::shared_ptr<FrameSlot> s) {
        Entry& e = entries[next];
        next     = (next + 1u) & (kCap - 1u);
        e.owner  = owner;
        e.pic    = pic;
        e.slot   = std::move(s);
        return e.slot.get();
    }
};

thread_local TlMeSlotCache tl_me_slots;

class SvtMetalMePipeline {
public:
    static SvtMetalMePipeline& instance() {
        static SvtMetalMePipeline inst;
        return inst;
    }

    bool is_enabled() {
        ensure_env_initialized();
        return gpu_allowed_.load(std::memory_order_acquire);
    }

    void configure(int enc_mode) {
        ensure_env_initialized();
        // Fast presets (>= 8): once entropy-context inheritance is off (metalav1_cdf_inherit() in SVT's
        // enc_mode_config.c) the encoder is CPU-bound instead of waiting on entropy coding, and the Metal
        // ME lane becomes a net win (BENCHMARKS section 9), so it is the default there. The brain stays
        // off (measured 3-5% slower at P10/P12). Environment variables always win.
        const char* env_inh = std::getenv("METALAV1_CDF_INHERIT");
        const char* env_off = std::getenv("METALAV1_CDF_INHERIT_OFF_PRESET");
        const int   off_preset  = env_off ? std::atoi(env_off) : 8;
        const bool  inherit_off = env_inh ? std::atoi(env_inh) == 0
                                          : (gpu_allowed_.load(std::memory_order_acquire) && !me_exact_env_set_ &&
                                             enc_mode >= off_preset);
        if (!me_exact_env_set_ && enc_mode >= 8 && inherit_off) approx_me_ = true;
        preset_brain_off_.store(!brain_env_set_ && enc_mode >= 8, std::memory_order_release);
        metalav1_hme_configure(enc_mode);
    }

    int brain_level() {
        ensure_env_initialized();
        if (!gpu_allowed_.load(std::memory_order_acquire)) return 0;
        if (preset_brain_off_.load(std::memory_order_acquire)) return 0;
        // The brain changes encoder decisions; by default it only runs alongside the approximate ME
        // (METALAV1_ME_EXACT=0), so default encodes stay identical to CPU-only SVT-AV1.
        if (!brain_env_set_ && !approx_me_) return 0;
        ensure_metal_initialized();
        if (!enabled_.load(std::memory_order_acquire) || pso_brain_ == nil) return 0;
        return brain_level_.load(std::memory_order_acquire);
    }

    uint32_t brain_mask() {
        ensure_env_initialized();
        return brain_mask_.load(std::memory_order_acquire);
    }

    int get_sb_brain(uint64_t picture_number, uint32_t sb_origin_x, uint32_t sb_origin_y,
                     uint32_t sb_size, MetalAv1SbBrain* out_brain) {
        if (!out_brain || brain_level() <= 0) return 0;
        std::shared_ptr<FrameBrainEntry> entry;
        {
            std::lock_guard<std::mutex> lk(brain_mtx_);
            auto it = brain_cache_.find(picture_number);
            if (it == brain_cache_.end()) return 0;
            entry = it->second;
        }
        const uint32_t bx0 = sb_origin_x >> 6;
        const uint32_t by0 = sb_origin_y >> 6;
        if (bx0 >= entry->sbs_x || by0 >= entry->sbs_y) return 0;

        const uint32_t span = (sb_size > 64u) ? 2u : 1u;
        MetalAv1SbBrain agg{};
        bool any = false;
        for (uint32_t dy = 0; dy < span; ++dy) {
            const uint32_t by = by0 + dy;
            if (by >= entry->sbs_y) continue;
            for (uint32_t dx = 0; dx < span; ++dx) {
                const uint32_t bx = bx0 + dx;
                if (bx >= entry->sbs_x) continue;
                const MetalAv1SbBrain& cur = entry->sbs[by * entry->sbs_x + bx];
                if (!cur.valid) return 0;
                if (!any) {
                    agg = cur;
                    any = true;
                } else {
                    // Conservative aggregation across 64x64 quadrants of a 128x128 SB
                    agg.sad64_per_px_q4  = std::max(agg.sad64_per_px_q4,  cur.sad64_per_px_q4);
                    agg.split_gain_64_32 = std::max(agg.split_gain_64_32, cur.split_gain_64_32);
                    agg.split_gain_32_16 = std::max(agg.split_gain_32_16, cur.split_gain_32_16);
                    agg.split_gain_16_8  = std::max(agg.split_gain_16_8,  cur.split_gain_16_8);
                    agg.mv_spread_32     = std::max(agg.mv_spread_32,     cur.mv_spread_32);
                    agg.mv_spread_16     = std::max(agg.mv_spread_16,     cur.mv_spread_16);
                    agg.sb_var           = std::max(agg.sb_var,           cur.sb_var);
                    agg.inter_satd_q4    = std::max(agg.inter_satd_q4,    cur.inter_satd_q4);
                    agg.intra_satd_q4    = std::min(agg.intra_satd_q4,    cur.intra_satd_q4);
                    agg.ref_margin_pct   = std::min(agg.ref_margin_pct,   cur.ref_margin_pct);
                    agg.subpel_gain_pct  = std::max(agg.subpel_gain_pct,  cur.subpel_gain_pct);
                    agg.anisotropy       = std::max(agg.anisotropy,       cur.anisotropy);
                }
            }
        }
        if (!any) return 0;
        *out_brain = agg;
        return 1;
    }

    uint32_t md_thread_boost() {
        ensure_env_initialized();
        if (!gpu_allowed_.load(std::memory_order_acquire)) return 0;
        if (const char* env_b = std::getenv("METALAV1_MD_BOOST")) {
            int v = std::atoi(env_b);
            return v > 0 ? static_cast<uint32_t>(v) : 0u;
        }
        return 0u;
    }

    int submit_frame_async(const MetalAv1FrameMeRequest* req) {
        ensure_env_initialized();
        // The approximate GPU ME (a different search from SVT-AV1's, which costs BD-rate) only runs
        // when explicitly requested with METALAV1_ME_EXACT=0 or at fast presets (configure()).
        if (!approx_me_ || !gpu_allowed_.load(std::memory_order_acquire) || !req || req->num_refs == 0) {
            return 0;
        }
        ensure_metal_initialized();
        if (!enabled_.load(std::memory_order_acquire)) {
            return 0;
        }

        const uint32_t num_sbs = req->sbs_x * req->sbs_y;
        if (num_sbs == 0 || req->num_refs > METALAV1_SVT_MAX_TOTAL_REFS) {
            return 0;
        }
        if (trace_left_.load(std::memory_order_relaxed) > 0 && trace_left_.fetch_sub(1) > 0) {
            std::fprintf(stderr, "[MetalAV1 trace] pic=%llu refs=%u sub_sad=%u hme_l0=%u hme_l1=%u prune=%u |",
                         static_cast<unsigned long long>(req->picture_number), req->num_refs, req->sub_sad,
                         req->enable_hme_l0, req->enable_hme_l1, req->hme_prune_pct);
            for (uint32_t r = 0; r < req->num_refs; ++r) {
                const auto& rd = req->refs[r];
                std::fprintf(stderr, " L%uR%u me=%dx%d l0=%dx%d l1=%dx%d", rd.list_index, rd.ref_index, rd.me_rx,
                             rd.me_ry, rd.hme_l0_rx, rd.hme_l0_ry, rd.hme_l1_rx, rd.hme_l1_ry);
            }
            std::fprintf(stderr, "\n");
        }

        if (!req->src_full.y_buffer ||
            req->sbs_x * 64u > req->src_full.width + req->src_full.border ||
            req->sbs_y * 64u > req->src_full.height + req->src_full.border) {
            ++stat_fallbacks_;
            return 0;
        }

        {
            std::lock_guard<std::mutex> lock(slots_mtx_);
            if (active_slots_.size() >= kMaxInFlightFrames) {
                ++stat_fallbacks_;
                return 0;
            }
            if (active_slots_.find(req->picture_number) != active_slots_.end()) {
                return 1;
            }
        }

        const bool use_vt = vt_me_enabled_.load(std::memory_order_acquire) &&
                            req->src_full.width >= 320 && req->src_full.height >= 240;

        const auto t_up0     = Clock::now();
        auto slot            = std::make_shared<FrameSlot>();
        slot->picture_number = req->picture_number;
        slot->sbs_x          = req->sbs_x;
        slot->sbs_y          = req->sbs_y;
        slot->num_sbs        = num_sbs;
        slot->num_refs       = req->num_refs;

        auto src_full = get_or_upload_plane(req->picture_number, 0, req->src_full, use_vt);
        if (!src_full) {
            ++stat_fallbacks_;
            return 0;
        }
        slot->retained_planes.push_back(src_full);

        std::shared_ptr<CachedPlane> src_quarter;
        std::shared_ptr<CachedPlane> src_sixteenth;
        const bool need_gpu_hme = !use_vt || !src_full->vt_luma_pb;

        if (need_gpu_hme) {
            if (req->enable_hme_l1 && req->src_quarter.y_buffer &&
                req->sbs_x * 32u <= req->src_quarter.width + req->src_quarter.border &&
                req->sbs_y * 32u <= req->src_quarter.height + req->src_quarter.border) {
                src_quarter = get_or_upload_plane(req->picture_number, 1, req->src_quarter, false);
                if (src_quarter) slot->retained_planes.push_back(src_quarter);
            }
            if (req->enable_hme_l0 && req->src_sixteenth.y_buffer &&
                req->sbs_x * 16u <= req->src_sixteenth.width + req->src_sixteenth.border &&
                req->sbs_y * 16u <= req->src_sixteenth.height + req->src_sixteenth.border) {
                src_sixteenth = get_or_upload_plane(req->picture_number, 2, req->src_sixteenth, false);
                if (src_sixteenth) slot->retained_planes.push_back(src_sixteenth);
            }
        }

        struct RefPlanes {
            std::shared_ptr<CachedPlane> full;
            std::shared_ptr<CachedPlane> quarter;
            std::shared_ptr<CachedPlane> sixteenth;
        };
        RefPlanes ref_planes[METALAV1_SVT_MAX_TOTAL_REFS];
        bool all_vt_ready = use_vt && (src_full->vt_luma_pb != nullptr);

        for (uint32_t r = 0; r < req->num_refs; ++r) {
            const auto& rd = req->refs[r];
            if (rd.list_index >= METALAV1_SVT_MAX_LISTS || rd.ref_index >= METALAV1_SVT_MAX_REFS_PER_LIST) {
                ++stat_fallbacks_;
                return 0;
            }
            ref_planes[r].full = get_or_upload_plane(rd.picture_number, 0, rd.full, use_vt);
            if (!ref_planes[r].full) {
                ++stat_fallbacks_;
                return 0;
            }
            if (!ref_planes[r].full->vt_luma_pb) all_vt_ready = false;
            slot->retained_planes.push_back(ref_planes[r].full);

            if (need_gpu_hme) {
                if (src_quarter && rd.quarter.y_buffer) {
                    ref_planes[r].quarter = get_or_upload_plane(rd.picture_number, 1, rd.quarter, false);
                    if (ref_planes[r].quarter) slot->retained_planes.push_back(ref_planes[r].quarter);
                }
                if (src_sixteenth && rd.sixteenth.y_buffer) {
                    ref_planes[r].sixteenth = get_or_upload_plane(rd.picture_number, 2, rd.sixteenth, false);
                    if (ref_planes[r].sixteenth) slot->retained_planes.push_back(ref_planes[r].sixteenth);
                }
            }
            slot->ref_map[rd.list_index][rd.ref_index] = static_cast<int8_t>(r);
        }

        const auto t_up1 = Clock::now();
        stat_upload_ms_total_.fetch_add(static_cast<uint64_t>(elapsed_ms(t_up0, t_up1) * 1000.0),
                                        std::memory_order_relaxed);

        const size_t total_pus  = static_cast<size_t>(req->num_refs) * num_sbs * METALAV1_SVT_SB64_PU_COUNT;
        const size_t total_meta = static_cast<size_t>(req->num_refs) * num_sbs * 4u;
        slot->out_sads = memory_->acquire(total_pus * sizeof(uint32_t), metalav1::StorageMode::Shared);
        slot->out_mvs  = memory_->acquire(total_pus * sizeof(uint32_t), metalav1::StorageMode::Shared);
        slot->out_meta = memory_->acquire(total_meta * sizeof(uint32_t), metalav1::StorageMode::Shared);
            if (pso_brain_ != nil && brain_level() > 0) {
            slot->out_brain = memory_->acquire(num_sbs * sizeof(MetalAv1SbBrain), metalav1::StorageMode::Shared);
        }
        if (!slot->out_sads.valid() || !slot->out_mvs.valid() || !slot->out_meta.valid()) {
            ++stat_fallbacks_;
            return 0;
        }

        // --- PATH A: Phase 4.2 Tri-Accelerator Async Path (VTMotionEstimationSession HW HME -> Narrow Metal SB64 ME) ---
        if (all_vt_ready) {
            if (@available(macOS 26.0, *)) {
                {
                    std::lock_guard<std::mutex> lock(slots_mtx_);
                    active_slots_[req->picture_number] = slot;
                }
                ++stat_gpu_frames_;

                // Snapshot lightweight request metadata + retained shared_ptrs onto serial background VT->Metal queue
                // so pd_process.c returns IMMEDIATELY with zero stall!
                MetalAv1FrameMeRequest req_copy = *req;
                std::vector<std::shared_ptr<CachedPlane>> ref_full_vec;
                ref_full_vec.reserve(req->num_refs);
                for (uint32_t r = 0; r < req->num_refs; ++r) {
                    ref_full_vec.push_back(ref_planes[r].full);
                }

                dispatch_async(vt_dispatch_queue_, ^{
                    run_vt_plus_metal_slot(slot, req_copy, src_full, ref_full_vec);
                });
                return 1;
            }
        }

        // --- PATH B: Pure Metal GPU HME L0 + HME L1 + 85-Partition SB64 ME ---
        const size_t hme_buf_bytes = static_cast<size_t>(req->num_refs) * num_sbs * sizeof(metalav1::MotionVectorResult);
        auto hme_l0_buf = memory_->acquire(hme_buf_bytes, metalav1::StorageMode::Private);
        auto hme_l1_buf = memory_->acquire(hme_buf_bytes, metalav1::StorageMode::Private);
        if (!hme_l0_buf.valid() || !hme_l1_buf.valid()) {
            ++stat_fallbacks_;
            return 0;
        }

        void* cb_handle = queue_->begin_command_buffer();
        if (!cb_handle) {
            ++stat_fallbacks_;
            return 0;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            id<MTLBuffer> out_sads_mtl = (__bridge id<MTLBuffer>)slot->out_sads.native_handle();
            id<MTLBuffer> out_mvs_mtl  = (__bridge id<MTLBuffer>)slot->out_mvs.native_handle();
            id<MTLBuffer> out_meta_mtl = (__bridge id<MTLBuffer>)slot->out_meta.native_handle();
            id<MTLBuffer> hme_l0_mtl   = (__bridge id<MTLBuffer>)hme_l0_buf.native_handle();
            id<MTLBuffer> hme_l1_mtl   = (__bridge id<MTLBuffer>)hme_l1_buf.native_handle();

            const NSUInteger hme_ref_stride = static_cast<NSUInteger>(num_sbs) * sizeof(metalav1::MotionVectorResult);
            bool did_l0[METALAV1_SVT_MAX_TOTAL_REFS] = {};
            bool did_l1[METALAV1_SVT_MAX_TOTAL_REFS] = {};
            bool any_l0 = false;
            bool any_l1 = false;

            // METALAV1_ME_PROFILE_SKIP (profiling only; output is NOT valid): 1=HME L0, 2=HME L1, 4=SB64 ME.
            const uint32_t prof_skip = prof_skip_;
            [enc setComputePipelineState:pso_hme_];
            for (uint32_t r = 0; r < req->num_refs; ++r) {
                const auto& rd = req->refs[r];
                if (!(prof_skip & 1u) && src_sixteenth && ref_planes[r].sixteenth && rd.hme_l0_rx > 0 && rd.hme_l0_ry > 0) {
                    const uint32_t rows_eff = req->sub_sad ? 8u : 16u;
                    const int32_t  pad      = std::max(0, static_cast<int32_t>(ref_planes[r].sixteenth->border) - 1);
                    const TgLayout tg       = compute_hme_tg_layout(16u, rows_eff, rd.hme_l0_rx, rd.hme_l0_ry, max_tg_mem_, 256);
                    const NSUInteger h_off  = static_cast<NSUInteger>(r) * hme_ref_stride;

                    [enc setBuffer:(__bridge id<MTLBuffer>)src_sixteenth->buffer.native_handle() offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)ref_planes[r].sixteenth->buffer.native_handle() offset:0 atIndex:1];
                    [enc setBuffer:hme_l0_mtl offset:h_off atIndex:2];
                    [enc setBuffer:hme_l0_mtl offset:h_off atIndex:3];

                    SvtHmeParamsGPU hp{
                        ref_planes[r].sixteenth->width, ref_planes[r].sixteenth->height,
                        src_sixteenth->stride, src_sixteenth->origin_offset,
                        ref_planes[r].sixteenth->stride, ref_planes[r].sixteenth->origin_offset,
                        pad, req->sbs_x, req->sbs_y, 16u,
                        rd.hme_l0_rx, rd.hme_l0_ry, req->sub_sad, 0u,
                        tg.tile_stride, tg.use_tg_ref
                    };
                    [enc setBytes:&hp length:sizeof(hp) atIndex:4];
                    [enc setThreadgroupMemoryLength:tg.tg_bytes atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(num_sbs, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg.tg_threads, 1, 1)];
                    did_l0[r] = true;
                    any_l0    = true;
                }
            }

            if (any_l0) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            for (uint32_t r = 0; r < req->num_refs; ++r) {
                const auto& rd = req->refs[r];
                if (!(prof_skip & 2u) && src_quarter && ref_planes[r].quarter && rd.hme_l1_rx > 0 && rd.hme_l1_ry > 0) {
                    const uint32_t rows_eff = req->sub_sad ? 16u : 32u;
                    const int32_t  pad      = std::max(0, static_cast<int32_t>(ref_planes[r].quarter->border) - 1);
                    const TgLayout tg       = compute_hme_tg_layout(32u, rows_eff, rd.hme_l1_rx, rd.hme_l1_ry, max_tg_mem_, 256);
                    const NSUInteger h_off  = static_cast<NSUInteger>(r) * hme_ref_stride;

                    [enc setBuffer:(__bridge id<MTLBuffer>)src_quarter->buffer.native_handle() offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)ref_planes[r].quarter->buffer.native_handle() offset:0 atIndex:1];
                    [enc setBuffer:hme_l0_mtl offset:h_off atIndex:2];
                    [enc setBuffer:hme_l1_mtl offset:h_off atIndex:3];

                    SvtHmeParamsGPU hp{
                        ref_planes[r].quarter->width, ref_planes[r].quarter->height,
                        src_quarter->stride, src_quarter->origin_offset,
                        ref_planes[r].quarter->stride, ref_planes[r].quarter->origin_offset,
                        pad, req->sbs_x, req->sbs_y, 32u,
                        rd.hme_l1_rx, rd.hme_l1_ry, req->sub_sad, did_l0[r] ? 1u : 0u,
                        tg.tile_stride, tg.use_tg_ref
                    };
                    [enc setBytes:&hp length:sizeof(hp) atIndex:4];
                    [enc setThreadgroupMemoryLength:tg.tg_bytes atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(num_sbs, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg.tg_threads, 1, 1)];
                    did_l1[r] = true;
                    any_l1    = true;
                }
            }

            if (any_l1) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            // Only allow cross-ref GPU HME pruning if ALL refs produced the exact same HME buffer
            // (prevents reading stale/uninitialized private HME slots on mixed-availability frames).
            bool all_same_l1 = true;
            bool all_same_l0 = true;
            for (uint32_t r = 0; r < req->num_refs; ++r) {
                if (!did_l1[r]) all_same_l1 = false;
                if (!did_l0[r]) all_same_l0 = false;
            }
            const bool can_cross_prune = (all_same_l1 || (!any_l1 && all_same_l0)) && (req->hme_prune_pct > 0);

            [enc setComputePipelineState:pso_sb64_];
            for (uint32_t r = 0; r < req->num_refs && !(prof_skip & 4u); ++r) {
                const auto& rd          = req->refs[r];
                const uint32_t rows_eff = req->sub_sad ? 32u : 64u;
                const TgLayout tg       = compute_hme_tg_layout(64u, rows_eff, rd.me_rx, rd.me_ry, max_tg_mem_, 3712);
                const int32_t  pad      = std::min(63, std::max(0, static_cast<int32_t>(ref_planes[r].full->border) - 1));

                const NSUInteger pu_byte_off   = static_cast<NSUInteger>(r) * num_sbs * METALAV1_SVT_SB64_PU_COUNT * sizeof(uint32_t);
                const NSUInteger meta_byte_off = static_cast<NSUInteger>(r) * num_sbs * 4u * sizeof(uint32_t);

                [enc setBuffer:(__bridge id<MTLBuffer>)src_full->buffer.native_handle() offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)ref_planes[r].full->buffer.native_handle() offset:0 atIndex:1];
                [enc setBuffer:(did_l1[r] ? hme_l1_mtl : hme_l0_mtl) offset:0 atIndex:2];
                [enc setBuffer:out_sads_mtl offset:pu_byte_off atIndex:3];
                [enc setBuffer:out_mvs_mtl  offset:pu_byte_off atIndex:4];
                [enc setBuffer:out_meta_mtl offset:meta_byte_off atIndex:5];

                const uint32_t hme_prune_pct = can_cross_prune ? static_cast<uint32_t>(req->hme_prune_pct) : 0u;
                SvtSb64ParamsGPU sp{
                    req->aligned_width, req->aligned_height,
                    src_full->stride, src_full->origin_offset,
                    ref_planes[r].full->stride, ref_planes[r].full->origin_offset,
                    pad, req->sbs_x, req->sbs_y,
                    rd.me_rx, rd.me_ry, req->sub_sad,
                    (did_l1[r] || did_l0[r]) ? 1u : 0u,
                    did_l1[r] ? 2 : 4,
                    tg.tile_stride, tg.use_tg_ref,
                    r, req->num_refs, rd.ref_index, hme_prune_pct
                };
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc setThreadgroupMemoryLength:tg.tg_bytes atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(num_sbs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // --- Stage 4: Fused GPU Lookahead Brain V2 (~0.25 ms @ 1080p, zero extra syncs!) ---
            if (pso_brain_ != nil && slot->out_brain.valid()) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:pso_brain_];
                [enc setBuffer:(__bridge id<MTLBuffer>)src_full->buffer.native_handle() offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)ref_planes[0].full->buffer.native_handle() offset:0 atIndex:1];
                [enc setBuffer:out_sads_mtl offset:0 atIndex:2];
                [enc setBuffer:out_mvs_mtl  offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)slot->out_brain.native_handle() offset:0 atIndex:4];
                const int32_t r0_pad = std::min(63, std::max(0, static_cast<int32_t>(ref_planes[0].full->border) - 1));
                SvtBrainParamsGPU bp{
                    req->aligned_width, req->aligned_height,
                    src_full->stride, src_full->origin_offset,
                    ref_planes[0].full->stride, ref_planes[0].full->origin_offset,
                    r0_pad, req->sbs_x, req->sbs_y, req->num_refs
                };
                [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(num_sbs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            [enc endEncoding];
        }

        slot->scratch_buffers.push_back(std::move(hme_l0_buf));
        slot->scratch_buffers.push_back(std::move(hme_l1_buf));
        slot->submission = queue_->commit_async(cb_handle);
        slot->submitted  = true;

        {
            std::lock_guard<std::mutex> lock(slots_mtx_);
            active_slots_[req->picture_number] = std::move(slot);
        }
        ++stat_gpu_frames_;
        return 1;
    }

    int fetch_sb_me(
        uint64_t       picture_number,
        uint32_t       sb_index,
        uint32_t       num_lists,
        const uint8_t  num_refs[METALAV1_SVT_MAX_LISTS],
        uint32_t       p_sb_best_sad[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST][METALAV1_SVT_SB64_PU_COUNT],
        uint32_t       p_sb_best_mv[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST][METALAV1_SVT_SB64_PU_COUNT],
        uint32_t       zz_sad[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST],
        uint64_t       hme_sad[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST],
        int16_t        hme_sc_x[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST],
        int16_t        hme_sc_y[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST]) {
        if (!approx_me_ || !enabled_.load(std::memory_order_acquire)) return 0;
        FrameSlot* slot = tl_me_slots.find(this, picture_number);
        if (!slot) {
            std::shared_ptr<FrameSlot> sp;
            {
                std::lock_guard<std::mutex> lock(slots_mtx_);
                auto it = active_slots_.find(picture_number);
                if (it == active_slots_.end()) return 0;
                sp = it->second;
            }
            slot = tl_me_slots.insert(this, picture_number, std::move(sp));
        }

        if (sb_index >= slot->num_sbs) return 0;

        if (!slot->ready.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> wlock(slot->wait_mtx);
            if (!slot->ready.load(std::memory_order_relaxed)) {
                const auto tw0 = Clock::now();
                slot->submit_cv.wait(wlock, [&]() { return slot->submitted || slot->failed; });
                if (slot->failed) {
                    slot->ready.store(true, std::memory_order_release);
                    return 0;
                }
                slot->submission.wait();
                const auto tw1 = Clock::now();
                stat_wait_ms_total_.fetch_add(static_cast<uint64_t>(elapsed_ms(tw0, tw1) * 1000.0),
                                              std::memory_order_relaxed);
                stat_gpu_kernel_us_total_.fetch_add(
                    static_cast<uint64_t>(slot->submission.gpu_kernel_ms() * 1000.0),
                    std::memory_order_relaxed);
                // Publish compact GPU Lookahead Brain features (~8 KiB/frame) for downstream Mode Decision
                if (slot->out_brain.valid()) {
                    auto bentry   = std::make_shared<FrameBrainEntry>();
                    bentry->sbs_x = slot->sbs_x;
                    bentry->sbs_y = slot->sbs_y;
                    bentry->sbs.resize(slot->num_sbs);
                    std::memcpy(bentry->sbs.data(), slot->out_brain.data(),
                                slot->num_sbs * sizeof(MetalAv1SbBrain));
                    std::lock_guard<std::mutex> blk(brain_mtx_);
                    bentry->last_used = ++brain_clock_;
                    brain_cache_[slot->picture_number] = std::move(bentry);
                    if (brain_cache_.size() > kMaxBrainFrames) {
                        auto oldest = brain_cache_.begin();
                        for (auto it = brain_cache_.begin(); it != brain_cache_.end(); ++it) {
                            if (it->second->last_used < oldest->second->last_used) oldest = it;
                        }
                        brain_cache_.erase(oldest);
                    }
                }
                slot->scratch_buffers.clear();
                slot->retained_planes.clear();
                slot->ready.store(true, std::memory_order_release);
            }
        }
        if (slot->failed) return 0;

        const uint32_t* all_sads = slot->out_sads.as<const uint32_t>();
        const uint32_t* all_mvs  = slot->out_mvs.as<const uint32_t>();
        const uint32_t* all_meta = slot->out_meta.as<const uint32_t>();

        const uint32_t lists = std::min<uint32_t>(num_lists, METALAV1_SVT_MAX_LISTS);
        for (uint32_t l = 0; l < lists; ++l) {
            const uint32_t rcnt = std::min<uint32_t>(num_refs[l], METALAV1_SVT_MAX_REFS_PER_LIST);
            for (uint32_t r = 0; r < rcnt; ++r) {
                const int8_t rslot = slot->ref_map[l][r];
                if (rslot < 0) return 0;

                const size_t pu_off = (static_cast<size_t>(rslot) * slot->num_sbs + sb_index) * METALAV1_SVT_SB64_PU_COUNT;
                std::memcpy(p_sb_best_sad[l][r], all_sads + pu_off, METALAV1_SVT_SB64_PU_COUNT * sizeof(uint32_t));
                std::memcpy(p_sb_best_mv[l][r],  all_mvs  + pu_off, METALAV1_SVT_SB64_PU_COUNT * sizeof(uint32_t));

                const size_t meta_off = (static_cast<size_t>(rslot) * slot->num_sbs + sb_index) * 4u;
                zz_sad[l][r]          = all_meta[meta_off + 0];
                hme_sad[l][r]         = static_cast<uint64_t>(all_meta[meta_off + 1]);
                const uint32_t sc     = all_meta[meta_off + 2];
                hme_sc_x[l][r]        = static_cast<int16_t>(sc & 0xFFFFu);
                hme_sc_y[l][r]        = static_cast<int16_t>(sc >> 16);
            }
        }
        return 1;
    }

    bool intra_part_enabled() {
        if (!intra_part_env_) return false;
        ensure_env_initialized();
        if (!gpu_allowed_.load(std::memory_order_acquire)) return false;
        ensure_metal_initialized();
        return enabled_.load(std::memory_order_acquire) && pso_intra_part_ != nil;
    }

    int submit_intra_part(uint64_t pic, const MetalAv1PlaneDesc* src, uint32_t sbs_x, uint32_t sbs_y) {
        if (!intra_part_enabled() || !src || !src->y_buffer || sbs_x == 0 || sbs_y == 0) return 0;
        {
            std::lock_guard<std::mutex> lk(ipart_mtx_);
            if (ipart_slots_.count(pic)) return 1;
        }
        auto slot   = std::make_shared<IntraPartSlot>();
        slot->plane = get_or_upload_plane(pic, 0, *src, false);
        if (!slot->plane) return 0;
        const uint32_t nsb = sbs_x * sbs_y;
        slot->satd  = memory_->acquire(static_cast<size_t>(nsb) * METALAV1_SVT_SB64_PU_COUNT * 4u, metalav1::StorageMode::Shared);
        slot->mode  = memory_->acquire(static_cast<size_t>(nsb) * METALAV1_SVT_SB64_PU_COUNT, metalav1::StorageMode::Shared);
        slot->sbs_x = sbs_x;
        slot->sbs_y = sbs_y;
        void* cb_handle = queue_->begin_command_buffer();
        if (!cb_handle || !slot->satd.valid() || !slot->mode.valid()) return 0;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_intra_part_];
            [enc setBuffer:(__bridge id<MTLBuffer>)slot->plane->buffer.native_handle() offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)slot->satd.native_handle() offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)slot->mode.native_handle() offset:0 atIndex:2];
            const uint32_t prm[6] = {slot->plane->width, slot->plane->height, slot->plane->stride,
                                     slot->plane->origin_offset, sbs_x, sbs_y};
            [enc setBytes:prm length:sizeof(prm) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(nsb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        slot->submission = queue_->commit_async(cb_handle);
        std::lock_guard<std::mutex> lk(ipart_mtx_);
        ipart_slots_[pic] = std::move(slot);
        // Evict analyses far behind the newest intra picture (mode decision is long done with them).
        for (auto it = ipart_slots_.begin(); it != ipart_slots_.end();) {
            if (it->first + 256 < pic) {
                std::call_once(it->second->waited, [&]() { it->second->submission.wait(); });
                it = ipart_slots_.erase(it);
            } else {
                ++it;
            }
        }
        return 1;
    }

    int get_sb_intra_part(uint64_t pic, uint32_t sb_x, uint32_t sb_y, uint32_t* satd, uint8_t* mode) {
        std::shared_ptr<IntraPartSlot> slot;
        {
            std::lock_guard<std::mutex> lk(ipart_mtx_);
            auto it = ipart_slots_.find(pic);
            if (it == ipart_slots_.end()) return 0;
            slot = it->second;
        }
        if (sb_x >= slot->sbs_x || sb_y >= slot->sbs_y) return 0;
        std::call_once(slot->waited, [&]() { slot->submission.wait(); });
        const size_t off = (static_cast<size_t>(sb_y) * slot->sbs_x + sb_x) * METALAV1_SVT_SB64_PU_COUNT;
        std::memcpy(satd, slot->satd.as<const uint32_t>() + off, METALAV1_SVT_SB64_PU_COUNT * 4u);
        std::memcpy(mode, slot->mode.as<const uint8_t>() + off, METALAV1_SVT_SB64_PU_COUNT);
        return 1;
    }

    void release_intra_part(uint64_t pic) {
        std::shared_ptr<IntraPartSlot> slot;
        {
            std::lock_guard<std::mutex> lk(ipart_mtx_);
            auto it = ipart_slots_.find(pic);
            if (it == ipart_slots_.end()) return;
            slot = std::move(it->second);
            ipart_slots_.erase(it);
        }
        if (slot) std::call_once(slot->waited, [&]() { slot->submission.wait(); });  // never free in-flight buffers
    }

    void release_frame(uint64_t picture_number) {
        if (!approx_me_) return;
        std::shared_ptr<FrameSlot> removed;
        {
            std::lock_guard<std::mutex> lock(slots_mtx_);
            auto it = active_slots_.find(picture_number);
            if (it != active_slots_.end()) {
                removed = std::move(it->second);
                active_slots_.erase(it);
            }
        }
        if (removed) {
            removed->retired.store(true, std::memory_order_release);
        }
    }

    void shutdown() {
        {
            // Intra-partition slots hold buffers owned by memory_; release them while it is alive
            // (members are destroyed in reverse declaration order, after this runs).
            std::lock_guard<std::mutex> lk(ipart_mtx_);
            for (auto& kv : ipart_slots_) {
                std::call_once(kv.second->waited, [&]() { kv.second->submission.wait(); });
            }
            ipart_slots_.clear();
        }
        const uint64_t frames = stat_gpu_frames_.exchange(0, std::memory_order_acq_rel);
        const char* env_stats = std::getenv("METALAV1_STATS");
        if (env_stats && std::atoi(env_stats) != 0 && frames > 0) {
            const double avg_kern = static_cast<double>(stat_gpu_kernel_us_total_.load()) / (1000.0 * frames);
            const double avg_vt   = static_cast<double>(stat_vt_us_total_.load()) / (1000.0 * frames);
            const double avg_wait = static_cast<double>(stat_wait_ms_total_.load()) / (1000.0 * frames);
            const double avg_up   = static_cast<double>(stat_upload_ms_total_.load()) / (1000.0 * frames);
            const uint64_t hits   = stat_plane_hits_.load();
            const uint64_t misses = stat_plane_misses_.load();
            const double hit_pct  = (hits + misses) > 0 ? (100.0 * hits / (hits + misses)) : 0.0;
            std::fprintf(stderr,
                         "[MetalAV1] GPU ME Summary: frames=%llu fallbacks=%llu | "
                         "avg_vt_hw=%.2f ms avg_gpu_kernel=%.2f ms avg_cpu_wait=%.2f ms avg_upload=%.2f ms | "
                         "plane_cache_hit=%.1f%% (%llu/%llu)\n",
                         static_cast<unsigned long long>(frames),
                         static_cast<unsigned long long>(stat_fallbacks_.load()),
                         avg_vt, avg_kern, avg_wait, avg_up, hit_pct,
                         static_cast<unsigned long long>(hits),
                         static_cast<unsigned long long>(hits + misses));
        }
        if (vt_dispatch_queue_) {
            dispatch_sync(vt_dispatch_queue_, ^{
                if (@available(macOS 26.0, *)) {
                    if (vt_sess_) {
                        VTMotionEstimationSessionInvalidate(vt_sess_);
                        CFRelease(vt_sess_);
                        vt_sess_ = nullptr;
                    }
                }
            });
        }
        {
            std::lock_guard<std::mutex> lock(slots_mtx_);
            for (auto& kv : active_slots_) {
                if (kv.second) kv.second->retired.store(true, std::memory_order_release);
            }
            active_slots_.clear();
        }
        for (auto& e : tl_me_slots.entries) {
            e.slot.reset();
            e.owner = nullptr;
        }
        {
            std::lock_guard<std::mutex> lock(cache_mtx_);
            plane_cache_.clear();
        }
        {
            std::lock_guard<std::mutex> lock(brain_mtx_);
            brain_cache_.clear();
        }
    }

private:
    static constexpr size_t kMaxInFlightFrames = 64;  // >= 2 mini-GOPs so mini-GOP pre-submission never falls back
    static constexpr size_t kMaxCachedPlanes   = 96;
    static constexpr size_t kMaxBrainFrames    = 96;

    SvtMetalMePipeline() = default;
    ~SvtMetalMePipeline() { shutdown(); }

    void ensure_env_initialized() {
        std::call_once(env_init_once_, [this]() {
            const char* env_gpu = std::getenv("METALAV1_GPU");
            if (env_gpu && std::atoi(env_gpu) == 0) {
                gpu_allowed_.store(false, std::memory_order_release);
                return;
            }
            gpu_allowed_.store(true, std::memory_order_release);

            if (const char* env_ex = std::getenv("METALAV1_ME_EXACT")) {
                me_exact_env_set_ = true;
                approx_me_ = std::atoi(env_ex) == 0;
            }
            if (const char* env_br = std::getenv("METALAV1_BRAIN")) {
                brain_env_set_ = true;
                brain_level_.store(std::max(0, std::atoi(env_br)), std::memory_order_release);
            } else {
                brain_level_.store(1, std::memory_order_release);
            }
            if (const char* env_bm = std::getenv("METALAV1_BRAIN_MASK")) {
                brain_mask_.store(static_cast<uint32_t>(std::strtoul(env_bm, nullptr, 0)), std::memory_order_release);
            } else {
                // Default 0x27 = PD0 RDOQ (1) + GPU Depth (2) + GPU NSQ (4) + GPU Subpel-SATD (32)
                brain_mask_.store(0x27u, std::memory_order_release);
            }

            if (@available(macOS 26.0, *)) {
                const char* env_vt = std::getenv("METALAV1_VT_ME");
                // Default OFF unless requested (METALAV1_VT_ME=1) until benchmarked against GPU HME!
                if (env_vt && std::atoi(env_vt) != 0) {
                    vt_me_enabled_.store(true, std::memory_order_release);
                }
            }
        });
    }

    void ensure_metal_initialized() {
        ensure_env_initialized();
        if (!gpu_allowed_.load(std::memory_order_acquire)) return;
        std::call_once(init_once_, [this]() {
            @autoreleasepool {
                device_ = MTLCreateSystemDefaultDevice();
                if (device_ == nil) {
                    gpu_allowed_.store(false, std::memory_order_release);
                    return;
                }

                max_tg_mem_ = static_cast<size_t>([device_ maxThreadgroupMemoryLength]);
                std::string lib_path = resolve_svt_metallib_path();
                if (lib_path.empty()) {
                    std::fprintf(stderr, "[MetalAV1] Warning: metalav1_kernels.metallib not found; falling back to CPU ME.\n");
                    gpu_allowed_.store(false, std::memory_order_release);
                    return;
                }

                NSError* err = nil;
                NSURL* url   = [NSURL fileURLWithPath:[NSString stringWithUTF8String:lib_path.c_str()]];
                library_     = [device_ newLibraryWithURL:url error:&err];
                if (library_ == nil) {
                    gpu_allowed_.store(false, std::memory_order_release);
                    return;
                }

                id<MTLFunction> fn_hme   = [library_ newFunctionWithName:@"svt_hme_search_u8"];
                id<MTLFunction> fn_sb64  = [library_ newFunctionWithName:@"svt_me_sb64_multip_u8"];
                id<MTLFunction> fn_brain = [library_ newFunctionWithName:@"svt_gpu_brain_u8"];
                id<MTLFunction> fn_ipart = [library_ newFunctionWithName:@"svt_intra_part_costs_u8"];
                if (fn_ipart != nil && intra_part_env_) {
                    pso_intra_part_ = [device_ newComputePipelineStateWithFunction:fn_ipart error:&err];
                }
                if (fn_hme == nil || fn_sb64 == nil) {
                    gpu_allowed_.store(false, std::memory_order_release);
                    return;
                }

                pso_hme_  = [device_ newComputePipelineStateWithFunction:fn_hme error:&err];
                pso_sb64_ = [device_ newComputePipelineStateWithFunction:fn_sb64 error:&err];
                if (fn_brain != nil && (brain_env_set_ || !preset_brain_off_.load(std::memory_order_acquire))) {
                    pso_brain_ = [device_ newComputePipelineStateWithFunction:fn_brain error:&err];
                }
                if (pso_hme_ == nil || pso_sb64_ == nil) {
                    gpu_allowed_.store(false, std::memory_order_release);
                    return;
                }

                void* dev_ptr      = (__bridge void*)device_;
                memory_            = std::make_unique<metalav1::MemoryManager>(dev_ptr);
                queue_             = std::make_unique<metalav1::CommandQueue>(dev_ptr, 64);
                vt_dispatch_queue_ = dispatch_queue_create("com.metalav1.vt_me", DISPATCH_QUEUE_SERIAL);
                enabled_.store(true, std::memory_order_release);
            }
        });
    }

    API_AVAILABLE(macos(26.0))
    bool ensure_vt_session(uint32_t width, uint32_t height) {
        if (vt_sess_ && vt_width_ == width && vt_height_ == height) return true;
        if (vt_sess_) {
            VTMotionEstimationSessionInvalidate(vt_sess_);
            CFRelease(vt_sess_);
            vt_sess_ = nullptr;
        }
        const char* env_mp = std::getenv("METALAV1_VT_MULTIPASS");
        bool multipass     = (env_mp && std::atoi(env_mp) != 0);
        NSDictionary* opts = @{
            (__bridge NSString*)kVTMotionEstimationSessionCreationOption_MotionVectorSize : @16,
            (__bridge NSString*)kVTMotionEstimationSessionCreationOption_UseMultiPassSearch : @(multipass),
            (__bridge NSString*)kVTMotionEstimationSessionCreationOption_Label : @"MetalAV1",
        };
        OSStatus st = VTMotionEstimationSessionCreate(kCFAllocatorDefault, (__bridge CFDictionaryRef)opts,
                                                      width, height, &vt_sess_);
        if (st != noErr || !vt_sess_) {
            vt_sess_ = nullptr;
            return false;
        }
        vt_width_  = width;
        vt_height_ = height;
        return true;
    }

    API_AVAILABLE(macos(26.0))
    void run_vt_plus_metal_slot(const std::shared_ptr<FrameSlot>& slot,
                                const MetalAv1FrameMeRequest& req,
                                const std::shared_ptr<CachedPlane>& src_full,
                                const std::vector<std::shared_ptr<CachedPlane>>& ref_fulls) {
        const uint32_t num_sbs  = slot->num_sbs;
        const uint32_t num_refs = req.num_refs;

        auto mark_failed = [&]() {
            std::lock_guard<std::mutex> lk(slot->wait_mtx);
            slot->failed = true;
            slot->submit_cv.notify_all();
        };

        if (!ensure_vt_session(src_full->width, src_full->height)) {
            mark_failed();
            return;
        }

        auto vt_hme_buf = memory_->acquire(static_cast<size_t>(num_refs) * num_sbs * sizeof(metalav1::MotionVectorResult),
                                           metalav1::StorageMode::Shared);
        if (!vt_hme_buf.valid()) {
            mark_failed();
            return;
        }
        auto* hme_out = vt_hme_buf.as<metalav1::MotionVectorResult>();
        std::memset(hme_out, 0, static_cast<size_t>(num_refs) * num_sbs * sizeof(metalav1::MotionVectorResult));

        const auto tv0 = Clock::now();
        // Run VTMotionEstimationSession for all active references (hardware ANE/VT true-motion HME!)
        for (uint32_t r = 0; r < num_refs; ++r) {
            CVPixelBufferRef ref_pb = ref_fulls[r]->vt_luma_pb;
            CVPixelBufferRef cur_pb = src_full->vt_luma_pb;
            const uint32_t   r_idx  = r;
            const uint32_t   sbs_x  = req.sbs_x;
            const uint32_t   sbs_y  = req.sbs_y;

            VTMotionEstimationSessionEstimateMotionVectors(
                vt_sess_, ref_pb, cur_pb, 0, nullptr,
                ^(OSStatus status, VTMotionEstimationInfoFlags /*flags*/, CFDictionaryRef /*info*/, CVPixelBufferRef mv_pb) {
                    if (status != noErr || !mv_pb) return;
                    CVPixelBufferLockBaseAddress(mv_pb, kCVPixelBufferLock_ReadOnly);
                    const uint8_t* base = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(mv_pb));
                    const size_t   mw   = CVPixelBufferGetWidth(mv_pb);
                    const size_t   mh   = CVPixelBufferGetHeight(mv_pb);
                    const size_t   bpr  = CVPixelBufferGetBytesPerRow(mv_pb);

                    metalav1::MotionVectorResult* dst_ref = hme_out + static_cast<size_t>(r_idx) * num_sbs;
                    for (uint32_t sy = 0; sy < sbs_y; ++sy) {
                        for (uint32_t sx = 0; sx < sbs_x; ++sx) {
                            // Average the center 2x2 16x16 hardware MVs inside each 64x64 SB
                            float sum_x = 0.0f, sum_y = 0.0f;
                            int   cnt = 0;
                            for (uint32_t dy = 1; dy <= 2; ++dy) {
                                size_t my = std::min(mh - 1, static_cast<size_t>(sy * 4 + dy));
                                const __fp16* row = reinterpret_cast<const __fp16*>(base + my * bpr);
                                for (uint32_t dx = 1; dx <= 2; ++dx) {
                                    size_t mx = std::min(mw - 1, static_cast<size_t>(sx * 4 + dx));
                                    sum_x += static_cast<float>(row[mx * 2 + 0]);
                                    sum_y += static_cast<float>(row[mx * 2 + 1]);
                                    ++cnt;
                                }
                            }
                            int mvx = std::clamp(static_cast<int>(std::lround(sum_x / cnt)), -128, 128);
                            int mvy = std::clamp(static_cast<int>(std::lround(sum_y / cnt)), -128, 128);
                            dst_ref[sy * sbs_x + sx] = metalav1::MotionVectorResult{
                                static_cast<int16_t>(mvx), static_cast<int16_t>(mvy), 0u
                            };
                        }
                    }
                    CVPixelBufferUnlockBaseAddress(mv_pb, kCVPixelBufferLock_ReadOnly);
                });
        }
        VTMotionEstimationSessionCompleteFrames(vt_sess_);
        const auto tv1 = Clock::now();
        stat_vt_us_total_.fetch_add(static_cast<uint64_t>(elapsed_ms(tv0, tv1) * 1000.0), std::memory_order_relaxed);

        // Now dispatch narrow-window Metal 85-partition SB64 refinement around the hardware VT true-motion centers!
        void* cb_handle = queue_->begin_command_buffer();
        if (!cb_handle) {
            mark_failed();
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_handle;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            id<MTLBuffer> out_sads_mtl = (__bridge id<MTLBuffer>)slot->out_sads.native_handle();
            id<MTLBuffer> out_mvs_mtl  = (__bridge id<MTLBuffer>)slot->out_mvs.native_handle();
            id<MTLBuffer> out_meta_mtl = (__bridge id<MTLBuffer>)slot->out_meta.native_handle();
            id<MTLBuffer> vt_hme_mtl   = (__bridge id<MTLBuffer>)vt_hme_buf.native_handle();

            [enc setComputePipelineState:pso_sb64_];
            for (uint32_t r = 0; r < num_refs; ++r) {
                const auto& rd = req.refs[r];
                // Narrow refinement radius around VT hardware 16x16 true-motion center (4-pel quantized -> +-4..6 suffices!)
                const int32_t  ref_rx   = std::min(rd.me_rx, 6);
                const int32_t  ref_ry   = std::min(rd.me_ry, 4);
                const uint32_t rows_eff = req.sub_sad ? 32u : 64u;
                const TgLayout tg       = compute_hme_tg_layout(64u, rows_eff, ref_rx, ref_ry, max_tg_mem_, 3712);
                const int32_t  pad      = std::min(63, std::max(0, static_cast<int32_t>(ref_fulls[r]->border) - 1));

                const NSUInteger pu_byte_off   = static_cast<NSUInteger>(r) * num_sbs * METALAV1_SVT_SB64_PU_COUNT * sizeof(uint32_t);
                const NSUInteger meta_byte_off = static_cast<NSUInteger>(r) * num_sbs * 4u * sizeof(uint32_t);

                [enc setBuffer:(__bridge id<MTLBuffer>)src_full->buffer.native_handle() offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)ref_fulls[r]->buffer.native_handle() offset:0 atIndex:1];
                [enc setBuffer:vt_hme_mtl offset:0 atIndex:2];
                [enc setBuffer:out_sads_mtl offset:pu_byte_off atIndex:3];
                [enc setBuffer:out_mvs_mtl  offset:pu_byte_off atIndex:4];
                [enc setBuffer:out_meta_mtl offset:meta_byte_off atIndex:5];

                SvtSb64ParamsGPU sp{
                    req.aligned_width, req.aligned_height,
                    src_full->stride, src_full->origin_offset,
                    ref_fulls[r]->stride, ref_fulls[r]->origin_offset,
                    pad, req.sbs_x, req.sbs_y,
                    ref_rx, ref_ry, req.sub_sad,
                    1u, 1,  // has_hme_center = 1, hme_scale = 1 (VT MVs already full-pel!)
                    tg.tile_stride, tg.use_tg_ref,
                    r, num_refs, rd.ref_index, 0u  // VT doesn't provide SAD; SVT prunes via zz_sad/hme_sad/me_prune_ref
                };
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc setThreadgroupMemoryLength:tg.tg_bytes atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(num_sbs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
        }

        slot->scratch_buffers.push_back(std::move(vt_hme_buf));
        auto sub = queue_->commit_async(cb_handle);
        {
            std::lock_guard<std::mutex> lk(slot->wait_mtx);
            slot->submission = std::move(sub);
            slot->submitted  = true;
            slot->submit_cv.notify_all();
        }
    }

    static uint64_t plane_key(uint64_t picture_number, uint8_t level) {
        return (picture_number << 2) | static_cast<uint64_t>(level & 3u);
    }

    std::shared_ptr<CachedPlane> get_or_upload_plane(uint64_t picture_number, uint8_t level,
                                                     const MetalAv1PlaneDesc& desc, bool want_vt_pb) {
        if (!desc.y_buffer || desc.stride == 0 || desc.height == 0) return nullptr;

        const uint64_t key = plane_key(picture_number, level);
        {
            std::lock_guard<std::mutex> lock(cache_mtx_);
            auto it = plane_cache_.find(key);
            if (it != plane_cache_.end() &&
                it->second->source_ptr == desc.y_buffer &&
                it->second->width == desc.width &&
                it->second->height == desc.height &&
                it->second->stride == desc.stride &&
                it->second->border == desc.border) {
                if (want_vt_pb && !it->second->vt_luma_pb) {
                    it->second->vt_luma_pb = create_l008_pixel_buffer(desc);
                }
                it->second->last_used = ++lru_clock_;
                ++stat_plane_hits_;
                return it->second;
            }
        }

        const uint32_t origin_offset = desc.border * desc.stride + desc.border;
        const size_t   total_bytes   = static_cast<size_t>(desc.stride) * (desc.height + 2u * desc.border);
        const uint8_t* raw_base      = desc.y_buffer - origin_offset;

        auto entry    = std::make_shared<CachedPlane>();
        entry->buffer = memory_->acquire(total_bytes, metalav1::StorageMode::Shared);
        if (!entry->buffer.valid()) return nullptr;

        std::memcpy(entry->buffer.data(), raw_base, total_bytes);
        if (want_vt_pb) {
            entry->vt_luma_pb = create_l008_pixel_buffer(desc);
        }
        entry->width         = desc.width;
        entry->height        = desc.height;
        entry->stride        = desc.stride;
        entry->border        = desc.border;
        entry->origin_offset = origin_offset;
        entry->source_ptr    = desc.y_buffer;

        {
            std::lock_guard<std::mutex> lock(cache_mtx_);
            entry->last_used  = ++lru_clock_;
            plane_cache_[key] = entry;
            ++stat_plane_misses_;

            if (plane_cache_.size() > kMaxCachedPlanes) {
                auto oldest = plane_cache_.begin();
                for (auto it = plane_cache_.begin(); it != plane_cache_.end(); ++it) {
                    if (it->second->last_used < oldest->second->last_used) {
                        oldest = it;
                    }
                }
                plane_cache_.erase(oldest);
            }
        }
        return entry;
    }

    std::once_flag                                       env_init_once_;
    std::once_flag                                       init_once_;
    std::atomic<bool>                                    gpu_allowed_{false};
    std::atomic<bool>                                    enabled_{false};
    std::atomic<bool>                                    vt_me_enabled_{false};
    std::atomic<int>                                     brain_level_{0};
    bool                                                 approx_me_ = false;  // METALAV1_ME_EXACT=0
    bool                                                 me_exact_env_set_ = false;
    std::atomic<uint32_t>                                brain_mask_{0x27u};
    id<MTLDevice>                                        device_    = nil;
    id<MTLLibrary>                                       library_   = nil;
    id<MTLComputePipelineState>                          pso_hme_   = nil;
    id<MTLComputePipelineState>                          pso_sb64_  = nil;
    id<MTLComputePipelineState>                          pso_brain_ = nil;
    id<MTLComputePipelineState>                          pso_intra_part_ = nil;
    struct IntraPartSlot {
        std::shared_ptr<CachedPlane> plane;
        metalav1::BufferHandle       satd;
        metalav1::BufferHandle       mode;
        metalav1::SubmissionHandle   submission;
        uint32_t                     sbs_x = 0, sbs_y = 0;
        std::once_flag               waited;
    };
    std::mutex                                                  ipart_mtx_;
    std::unordered_map<uint64_t, std::shared_ptr<IntraPartSlot>> ipart_slots_;
    const bool intra_part_env_ = [] {
        const char* e = std::getenv("METALAV1_GPU_INTRA_PART");
        return e && std::atoi(e) != 0;
    }();
    size_t                                               max_tg_mem_ = 32768;
    std::unique_ptr<metalav1::MemoryManager>             memory_;
    std::unique_ptr<metalav1::CommandQueue>              queue_;
    dispatch_queue_t                                     vt_dispatch_queue_ = nil;

    API_AVAILABLE(macos(26.0))
    VTMotionEstimationSessionRef                         vt_sess_   = nullptr;
    uint32_t                                             vt_width_  = 0;
    uint32_t                                             vt_height_ = 0;

    std::mutex                                           cache_mtx_;
    std::unordered_map<uint64_t, std::shared_ptr<CachedPlane>> plane_cache_;
    uint64_t                                             lru_clock_ = 0;

    std::mutex                                           slots_mtx_;
    std::unordered_map<uint64_t, std::shared_ptr<FrameSlot>> active_slots_;

    std::mutex                                           brain_mtx_;
    std::unordered_map<uint64_t, std::shared_ptr<FrameBrainEntry>> brain_cache_;
    uint64_t                                             brain_clock_ = 0;

    std::atomic<uint64_t>                                stat_gpu_frames_{0};
    std::atomic<uint64_t>                                stat_fallbacks_{0};
    bool brain_env_set_ = false;
    std::atomic<bool> preset_brain_off_{false};
    const uint32_t prof_skip_ = [] {
        const char* e = std::getenv("METALAV1_ME_PROFILE_SKIP");
        return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 0)) : 0u;
    }();
    std::atomic<int>                                     trace_left_{[] {
        const char* e = std::getenv("METALAV1_ME_TRACE");  // print the first N frame requests
        return e ? std::atoi(e) : 0;
    }()};
    std::atomic<uint64_t>                                stat_vt_us_total_{0};
    std::atomic<uint64_t>                                stat_gpu_kernel_us_total_{0};
    std::atomic<uint64_t>                                stat_wait_ms_total_{0};
    std::atomic<uint64_t>                                stat_upload_ms_total_{0};
    std::atomic<uint64_t>                                stat_plane_hits_{0};
    std::atomic<uint64_t>                                stat_plane_misses_{0};
};

}  // namespace

extern "C" {

int metalav1_svt_is_enabled(void) {
    return SvtMetalMePipeline::instance().is_enabled() ? 1 : 0;
}

int metalav1_svt_brain_level(void) {
    return SvtMetalMePipeline::instance().brain_level();
}

uint32_t metalav1_svt_brain_mask(void) {
    return SvtMetalMePipeline::instance().brain_mask();
}

int metalav1_svt_get_sb_brain(uint64_t picture_number, uint32_t sb_origin_x, uint32_t sb_origin_y,
                              uint32_t sb_size, MetalAv1SbBrain* out_brain) {
    return SvtMetalMePipeline::instance().get_sb_brain(
        picture_number, sb_origin_x, sb_origin_y, sb_size, out_brain);
}

uint32_t metalav1_svt_md_thread_boost(void) {
    return SvtMetalMePipeline::instance().md_thread_boost();
}

int metalav1_svt_intra_part_enabled(void) {
    return SvtMetalMePipeline::instance().intra_part_enabled() ? 1 : 0;
}

int metalav1_svt_submit_intra_part(uint64_t picture_number, const MetalAv1PlaneDesc* src, uint32_t sbs_x,
                                   uint32_t sbs_y) {
    return SvtMetalMePipeline::instance().submit_intra_part(picture_number, src, sbs_x, sbs_y);
}

int metalav1_svt_get_sb_intra_part(uint64_t picture_number, uint32_t sb_x, uint32_t sb_y,
                                   uint32_t satd[METALAV1_SVT_SB64_PU_COUNT], uint8_t mode[METALAV1_SVT_SB64_PU_COUNT]) {
    return SvtMetalMePipeline::instance().get_sb_intra_part(picture_number, sb_x, sb_y, satd, mode);
}

void metalav1_svt_release_intra_part(uint64_t picture_number) {
    SvtMetalMePipeline::instance().release_intra_part(picture_number);
}

void metalav1_svt_configure(int enc_mode) {
    SvtMetalMePipeline::instance().configure(enc_mode);
}

int metalav1_svt_submit_frame_me_async(const MetalAv1FrameMeRequest* req) {
    return SvtMetalMePipeline::instance().submit_frame_async(req);
}

int metalav1_svt_fetch_sb_me(
    uint64_t       picture_number,
    uint32_t       sb_index,
    uint32_t       num_lists,
    const uint8_t  num_refs[METALAV1_SVT_MAX_LISTS],
    uint32_t       p_sb_best_sad[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST][METALAV1_SVT_SB64_PU_COUNT],
    uint32_t       p_sb_best_mv[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST][METALAV1_SVT_SB64_PU_COUNT],
    uint32_t       zz_sad[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST],
    uint64_t       hme_sad[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST],
    int16_t        hme_sc_x[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST],
    int16_t        hme_sc_y[METALAV1_SVT_MAX_LISTS][METALAV1_SVT_MAX_REFS_PER_LIST]) {
    return SvtMetalMePipeline::instance().fetch_sb_me(
        picture_number, sb_index, num_lists, num_refs,
        p_sb_best_sad, p_sb_best_mv, zz_sad, hme_sad, hme_sc_x, hme_sc_y);
}

void metalav1_svt_release_frame_me(uint64_t picture_number) {
    SvtMetalMePipeline::instance().release_frame(picture_number);
}

void metalav1_svt_shutdown(void) {
    SvtMetalMePipeline::instance().shutdown();
}

}  // extern "C"
