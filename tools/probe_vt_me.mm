#import <CoreFoundation/CoreFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>
#import <VideoToolbox/VTMotionEstimationSession.h>
#import <VideoToolbox/VTMotionEstimationSessionProperties.h>
#import <dispatch/dispatch.h>

#include <sys/resource.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double cpu_ms_now() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    double u = ru.ru_utime.tv_sec * 1000.0 + ru.ru_utime.tv_usec / 1000.0;
    double s = ru.ru_stime.tv_sec * 1000.0 + ru.ru_stime.tv_usec / 1000.0;
    return u + s;
}

void print_fourcc(OSType fcc) {
    char s[5] = {
        static_cast<char>((fcc >> 24) & 0xFF),
        static_cast<char>((fcc >> 16) & 0xFF),
        static_cast<char>((fcc >> 8) & 0xFF),
        static_cast<char>(fcc & 0xFF),
        '\0'
    };
    std::printf("'%s' (0x%08x)", s, static_cast<unsigned>(fcc));
}

CVPixelBufferRef make_nv12_buffer(uint32_t w, uint32_t h, const std::vector<uint8_t>& y_plane) {
    NSDictionary* attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey  : @YES,
    };
    CVPixelBufferRef pb = nullptr;
    CVReturn cr = CVPixelBufferCreate(kCFAllocatorDefault, w, h,
                                      kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                      (__bridge CFDictionaryRef)attrs, &pb);
    if (cr != kCVReturnSuccess || !pb) return nullptr;

    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t* y_dst = static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(pb, 0));
    size_t   y_bpr = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
    for (uint32_t r = 0; r < h; ++r) {
        std::memcpy(y_dst + r * y_bpr, y_plane.data() + static_cast<size_t>(r) * w, w);
    }
    uint8_t* uv_dst = static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(pb, 1));
    size_t   uv_bpr = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);
    std::memset(uv_dst, 128, uv_bpr * (h / 2));
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return pb;
}

CVPixelBufferRef make_p010_buffer(uint32_t w, uint32_t h, const std::vector<uint8_t>& y8) {
    NSDictionary* attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey  : @YES,
    };
    CVPixelBufferRef pb = nullptr;
    CVReturn cr = CVPixelBufferCreate(kCFAllocatorDefault, w, h,
                                      kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                                      (__bridge CFDictionaryRef)attrs, &pb);
    if (cr != kCVReturnSuccess || !pb) return nullptr;

    CVPixelBufferLockBaseAddress(pb, 0);
    uint16_t* y_dst = static_cast<uint16_t*>(CVPixelBufferGetBaseAddressOfPlane(pb, 0));
    size_t    y_bpr = CVPixelBufferGetBytesPerRowOfPlane(pb, 0) / sizeof(uint16_t);
    for (uint32_t r = 0; r < h; ++r) {
        for (uint32_t c = 0; c < w; ++c) {
            y_dst[r * y_bpr + c] = static_cast<uint16_t>(y8[static_cast<size_t>(r) * w + c]) << 8;
        }
    }
    uint16_t* uv_dst = static_cast<uint16_t*>(CVPixelBufferGetBaseAddressOfPlane(pb, 1));
    size_t    uv_bpr = CVPixelBufferGetBytesPerRowOfPlane(pb, 1) / sizeof(uint16_t);
    for (size_t i = 0; i < uv_bpr * (h / 2); ++i) uv_dst[i] = 0x8000;
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return pb;
}

void fill_rich_image(std::vector<uint8_t>& img, uint32_t w, uint32_t h, uint32_t seed) {
    img.resize(static_cast<size_t>(w) * h);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> jit(-10, 10);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            double fx = static_cast<double>(x);
            double fy = static_cast<double>(y);
            double v  = 128.0 +
                        40.0 * std::sin(fx * 0.031 + fy * 0.019) +
                        35.0 * std::cos(fx * 0.017 - fy * 0.047) +
                        25.0 * std::sin((fx * 0.011) * (fy * 0.013)) +
                        jit(rng);
            img[static_cast<size_t>(y) * w + x] = static_cast<uint8_t>(std::clamp(static_cast<int>(v), 16, 235));
        }
    }
}

void shift_image(const std::vector<uint8_t>& ref, std::vector<uint8_t>& cur, uint32_t w, uint32_t h, int dx, int dy) {
    cur.resize(static_cast<size_t>(w) * h);
    for (uint32_t y = 0; y < h; ++y) {
        int ry = std::clamp(static_cast<int>(y) + dy, 0, static_cast<int>(h - 1));
        for (uint32_t x = 0; x < w; ++x) {
            int rx = std::clamp(static_cast<int>(x) + dx, 0, static_cast<int>(w - 1));
            cur[static_cast<size_t>(y) * w + x] = ref[static_cast<size_t>(ry) * w + rx];
        }
    }
}

void probe_config(const char* label, uint32_t w, uint32_t h, int mv_size, bool multipass,
                  bool is_10bit, int gt_dx, int gt_dy, int iters, bool dump_props) {
    std::printf("\n=== %s (%ux%u, mv=%d, multipass=%d, 10bit=%d, shift=(%+d,%+d)) ===\n",
                label, w, h, mv_size, multipass ? 1 : 0, is_10bit ? 1 : 0, gt_dx, gt_dy);

    NSDictionary* opts = @{
        (__bridge NSString*)kVTMotionEstimationSessionCreationOption_MotionVectorSize : @(mv_size),
        (__bridge NSString*)kVTMotionEstimationSessionCreationOption_UseMultiPassSearch : @(multipass),
        (__bridge NSString*)kVTMotionEstimationSessionCreationOption_Label : @"MetalAV1Probe",
    };

    VTMotionEstimationSessionRef sess = nullptr;
    OSStatus st = VTMotionEstimationSessionCreate(kCFAllocatorDefault, (__bridge CFDictionaryRef)opts, w, h, &sess);
    if (st != noErr || !sess) {
        std::printf("  VTMotionEstimationSessionCreate FAILED: status=%d\n", static_cast<int>(st));
        return;
    }

    if (dump_props) {
        CFDictionaryRef src_attrs = nullptr;
        if (VTMotionEstimationSessionCopySourcePixelBufferAttributes(sess, &src_attrs) == noErr && src_attrs) {
            NSLog(@"Native Source PixelBuffer Attributes: %@", (__bridge NSDictionary*)src_attrs);
            CFRelease(src_attrs);
        }
        CFDictionaryRef props = nullptr;
        if (VTSessionCopySupportedPropertyDictionary(sess, &props) == noErr && props) {
            NSLog(@"Supported Session Properties: %@", (__bridge NSDictionary*)props);
            CFRelease(props);
        }
    }

    std::vector<uint8_t> ref_y, cur_y;
    fill_rich_image(ref_y, w, h, 2026);
    shift_image(ref_y, cur_y, w, h, gt_dx, gt_dy);

    CVPixelBufferRef ref_pb = is_10bit ? make_p010_buffer(w, h, ref_y) : make_nv12_buffer(w, h, ref_y);
    CVPixelBufferRef cur_pb = is_10bit ? make_p010_buffer(w, h, cur_y) : make_nv12_buffer(w, h, cur_y);
    if (!ref_pb || !cur_pb) {
        std::printf("  Failed to create CVPixelBuffers!\n");
        VTMotionEstimationSessionInvalidate(sess);
        CFRelease(sess);
        return;
    }

    // Warmup + inspect returned MV buffer format & values
    __block bool inspected = false;
    __block OSStatus cb_status = noErr;
    for (int i = 0; i < 3; ++i) {
        st = VTMotionEstimationSessionEstimateMotionVectors(
            sess, ref_pb, cur_pb, 0, nullptr,
            ^(OSStatus s, VTMotionEstimationInfoFlags /*flags*/, CFDictionaryRef /*info*/, CVPixelBufferRef mv_pb) {
                cb_status = s;
                if (!inspected && s == noErr && mv_pb) {
                    inspected = true;
                    OSType fcc = CVPixelBufferGetPixelFormatType(mv_pb);
                    size_t mw  = CVPixelBufferGetWidth(mv_pb);
                    size_t mh  = CVPixelBufferGetHeight(mv_pb);
                    size_t bpr = CVPixelBufferGetBytesPerRow(mv_pb);
                    size_t planes = CVPixelBufferGetPlaneCount(mv_pb);
                    std::printf("  MV CVPixelBuffer: %zux%zu, bpr=%zu (bytes/elem=%.1f), planes=%zu, format=",
                                mw, mh, bpr, mw ? static_cast<double>(bpr) / mw : 0.0, planes);
                    print_fourcc(fcc);
                    std::printf("\n");

                    CVPixelBufferLockBaseAddress(mv_pb, kCVPixelBufferLock_ReadOnly);
                    const uint8_t* base = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(mv_pb));
                    size_t cy = mh / 2;
                    size_t cx = mw / 2;
                    // Inspect center sample under multiple interpretations (int16x2, fp16x2, fp32x2)
                    if (bpr / mw >= 4 && bpr / mw < 8) {
                        const int16_t* i16 = reinterpret_cast<const int16_t*>(base + cy * bpr) + cx * 2;
                        const __fp16*  f16 = reinterpret_cast<const __fp16*>(base + cy * bpr) + cx * 2;
                        std::printf("  Center sample [%zu,%zu]: int16=(%d, %d) [qpel=(%.2f, %.2f)] | fp16=(%.3f, %.3f)\n",
                                    cx, cy, i16[0], i16[1], i16[0] / 4.0, i16[1] / 4.0,
                                    static_cast<double>(f16[0]), static_cast<double>(f16[1]));
                    } else if (bpr / mw >= 8) {
                        const float* f32 = reinterpret_cast<const float*>(base + cy * bpr) + cx * 2;
                        const int16_t* i16 = reinterpret_cast<const int16_t*>(base + cy * bpr) + cx * 4;
                        std::printf("  Center sample [%zu,%zu]: fp32=(%.3f, %.3f) | int16x4=(%d,%d,%d,%d)\n",
                                    cx, cy, f32[0], f32[1], i16[0], i16[1], i16[2], i16[3]);
                    }
                    CVPixelBufferUnlockBaseAddress(mv_pb, kCVPixelBufferLock_ReadOnly);
                }
            });
        if (st != noErr) {
            std::printf("  EstimateMotionVectors returned error: %d\n", static_cast<int>(st));
            break;
        }
    }
    VTMotionEstimationSessionCompleteFrames(sess);
    if (cb_status != noErr) {
        std::printf("  Callback status error: %d\n", static_cast<int>(cb_status));
    } else {
        // Timed benchmark (async pipelined submission + CompleteFrames)
        const double cpu0 = cpu_ms_now();
        const auto   t0   = Clock::now();
        for (int i = 0; i < iters; ++i) {
            VTMotionEstimationSessionEstimateMotionVectors(
                sess, ref_pb, cur_pb,
                kVTMotionEstimationFrameFlags_CurrentBufferWillBeNextReferenceBuffer,
                nullptr,
                ^(OSStatus /*s*/, VTMotionEstimationInfoFlags /*flags*/, CFDictionaryRef /*info*/, CVPixelBufferRef /*mv*/) {});
        }
        VTMotionEstimationSessionCompleteFrames(sess);
        const auto   t1   = Clock::now();
        const double cpu1 = cpu_ms_now();

        const double wall_ms = elapsed_ms(t0, t1) / iters;
        const double cpu_ms  = (cpu1 - cpu0) / iters;
        std::printf("  Throughput (%d frames): wall=%.3f ms/frame (%.1f fps) | CPU(user+sys)=%.3f ms/frame (%.1f%% of 1 core)\n",
                    iters, wall_ms, 1000.0 / wall_ms, cpu_ms, (cpu_ms / wall_ms) * 100.0);
    }

    CFRelease(ref_pb);
    CFRelease(cur_pb);
    VTMotionEstimationSessionInvalidate(sess);
    CFRelease(sess);
}

}  // namespace

int main() {
    if (@available(macOS 26.0, *)) {
        probe_config("1080p 8-bit 16x16 fast",      1920, 1080, 16, false, false, 23, -17, 40, true);
        probe_config("1080p 8-bit 16x16 multipass", 1920, 1080, 16, true,  false, 85, -40, 40, false);
        probe_config("1080p 8-bit 4x4   fast",      1920, 1080,  4, false, false, 23, -17, 40, false);
        probe_config("1080p 10-bit 16x16 fast",     1920, 1080, 16, false, true,  23, -17, 40, false);
        probe_config("4K    8-bit 16x16 fast",      3840, 2160, 16, false, false, 45, -30, 20, false);
        probe_config("4K    8-bit 16x16 multipass", 3840, 2160, 16, true,  false, 85, -40, 20, false);
        probe_config("4K    8-bit 4x4   fast",      3840, 2160,  4, false, false, 45, -30, 20, false);
    } else {
        std::printf("macOS 26.0+ required for VTMotionEstimationSession.\n");
    }
    return 0;
}
