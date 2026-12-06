#pragma once

#include "metalav1/types.h"

#include <cstdint>
#include <memory>

namespace metalav1 {

class SubmissionHandle {
public:
    SubmissionHandle();
    ~SubmissionHandle();

    SubmissionHandle(const SubmissionHandle&)            = delete;
    SubmissionHandle& operator=(const SubmissionHandle&) = delete;

    SubmissionHandle(SubmissionHandle&& other) noexcept;
    SubmissionHandle& operator=(SubmissionHandle&& other) noexcept;

    bool   valid() const noexcept { return impl_ != nullptr; }
    bool   is_complete() const;
    void   wait();
    double gpu_kernel_ms() const;

private:
    friend class CommandQueue;
    struct Impl;
    explicit SubmissionHandle(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

class CommandQueue {
public:
    explicit CommandQueue(void* mtl_device_handle, uint32_t max_in_flight = 4);
    ~CommandQueue();

    CommandQueue(const CommandQueue&)            = delete;
    CommandQueue& operator=(const CommandQueue&) = delete;

    void*    native_queue() const noexcept;
    uint32_t max_in_flight() const noexcept;
    uint32_t in_flight_count() const noexcept;

    // Creates a retained MTLCommandBuffer (bridged void*) and applies backpressure if queue is full.
    void* begin_command_buffer();

    // Commits asynchronously and returns a SubmissionHandle for non-blocking polling or waiting.
    SubmissionHandle commit_async(void* cmd_buf_handle);

    // Commits and blocks until completion, populating GPU kernel timing in ms.
    double commit_and_wait(void* cmd_buf_handle);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace metalav1
