#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include "metalav1/command_queue.h"

#include <atomic>
#include <utility>

namespace metalav1 {

struct SubmissionHandle::Impl {
    id<MTLCommandBuffer> cmd_buf = nil;
    std::atomic<bool>    completed{false};
    std::atomic<double>  gpu_ms{0.0};

    explicit Impl(id<MTLCommandBuffer> cb) : cmd_buf(cb) {}
};

SubmissionHandle::SubmissionHandle() = default;
SubmissionHandle::SubmissionHandle(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

SubmissionHandle::~SubmissionHandle() {
    if (impl_ && impl_->cmd_buf != nil && !impl_->completed.load(std::memory_order_acquire)) {
        [impl_->cmd_buf waitUntilCompleted];
    }
}

SubmissionHandle::SubmissionHandle(SubmissionHandle&& other) noexcept = default;
SubmissionHandle& SubmissionHandle::operator=(SubmissionHandle&& other) noexcept = default;

bool SubmissionHandle::is_complete() const {
    if (!impl_) return true;
    return impl_->completed.load(std::memory_order_acquire);
}

void SubmissionHandle::wait() {
    if (!impl_ || impl_->cmd_buf == nil) return;
    [impl_->cmd_buf waitUntilCompleted];
    if (!impl_->completed.load(std::memory_order_acquire)) {
        double start = [impl_->cmd_buf GPUStartTime];
        double end   = [impl_->cmd_buf GPUEndTime];
        if (end > start) {
            impl_->gpu_ms.store((end - start) * 1000.0, std::memory_order_release);
        }
        impl_->completed.store(true, std::memory_order_release);
    }
}

double SubmissionHandle::gpu_kernel_ms() const {
    if (!impl_) return 0.0;
    return impl_->gpu_ms.load(std::memory_order_acquire);
}

struct CommandQueue::Impl {
    id<MTLCommandQueue>   queue = nil;
    dispatch_semaphore_t  in_flight_sem = nil;
    uint32_t              max_in_flight = 4;
    std::atomic<uint32_t> in_flight{0};

    Impl(void* dev, uint32_t max_flight) : max_in_flight(max_flight > 0 ? max_flight : 1) {
        id<MTLDevice> device = (__bridge id<MTLDevice>)dev;
        if (device != nil) {
            queue = [device newCommandQueue];
        }
        in_flight_sem = dispatch_semaphore_create(static_cast<long>(max_in_flight));
    }
};

CommandQueue::CommandQueue(void* mtl_device_handle, uint32_t max_in_flight)
    : impl_(std::make_unique<Impl>(mtl_device_handle, max_in_flight)) {}

CommandQueue::~CommandQueue() = default;

void* CommandQueue::native_queue() const noexcept {
    return (__bridge void*)impl_->queue;
}

uint32_t CommandQueue::max_in_flight() const noexcept {
    return impl_->max_in_flight;
}

uint32_t CommandQueue::in_flight_count() const noexcept {
    return impl_->in_flight.load(std::memory_order_acquire);
}

void* CommandQueue::begin_command_buffer() {
    if (impl_->queue == nil) return nullptr;

    // Backpressure if max_in_flight command buffers are already active on the GPU.
    dispatch_semaphore_wait(impl_->in_flight_sem, DISPATCH_TIME_FOREVER);
    impl_->in_flight.fetch_add(1, std::memory_order_acq_rel);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            impl_->in_flight.fetch_sub(1, std::memory_order_acq_rel);
            dispatch_semaphore_signal(impl_->in_flight_sem);
            return nullptr;
        }
        return (void*)CFBridgingRetain(cb);
    }
}

SubmissionHandle CommandQueue::commit_async(void* cmd_buf_handle) {
    if (cmd_buf_handle == nullptr) return {};

    id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)cmd_buf_handle;
    auto handle_impl        = std::make_unique<SubmissionHandle::Impl>(cb);
    auto* raw_impl          = handle_impl.get();
    auto* queue_impl        = impl_.get();
    dispatch_semaphore_t sem = impl_->in_flight_sem;

    [cb addCompletedHandler:^(id<MTLCommandBuffer> completed_cb) {
        double start = [completed_cb GPUStartTime];
        double end   = [completed_cb GPUEndTime];
        if (end > start) {
            raw_impl->gpu_ms.store((end - start) * 1000.0, std::memory_order_release);
        }
        raw_impl->completed.store(true, std::memory_order_release);
        queue_impl->in_flight.fetch_sub(1, std::memory_order_acq_rel);
        dispatch_semaphore_signal(sem);
    }];

    [cb commit];
    return SubmissionHandle(std::move(handle_impl));
}

double CommandQueue::commit_and_wait(void* cmd_buf_handle) {
    if (cmd_buf_handle == nullptr) return 0.0;

    id<MTLCommandBuffer> cb  = (__bridge_transfer id<MTLCommandBuffer>)cmd_buf_handle;
    dispatch_semaphore_t sem = impl_->in_flight_sem;
    auto* queue_impl         = impl_.get();

    [cb addCompletedHandler:^(id<MTLCommandBuffer> /*completed_cb*/) {
        queue_impl->in_flight.fetch_sub(1, std::memory_order_acq_rel);
        dispatch_semaphore_signal(sem);
    }];

    [cb commit];
    [cb waitUntilCompleted];

    double start = [cb GPUStartTime];
    double end   = [cb GPUEndTime];
    return (end > start) ? (end - start) * 1000.0 : 0.0;
}

}  // namespace metalav1
