#pragma once

#include "metalav1/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace metalav1 {

class MemoryManager;

class BufferHandle {
public:
    BufferHandle() = default;
    ~BufferHandle();

    BufferHandle(const BufferHandle&)            = delete;
    BufferHandle& operator=(const BufferHandle&) = delete;

    BufferHandle(BufferHandle&& other) noexcept;
    BufferHandle& operator=(BufferHandle&& other) noexcept;

    bool        valid() const noexcept { return native_buffer_ != nullptr; }
    void*       data() const noexcept { return cpu_ptr_; }
    size_t      size() const noexcept { return requested_size_; }
    size_t      capacity() const noexcept { return capacity_; }
    StorageMode storage_mode() const noexcept { return mode_; }
    void*       native_handle() const noexcept { return native_buffer_; }

    template <typename T>
    T* as() const noexcept {
        return static_cast<T*>(cpu_ptr_);
    }

    void reset();

private:
    friend class MemoryManager;

    BufferHandle(MemoryManager* owner, void* native_buffer, void* cpu_ptr,
                 size_t requested_size, size_t capacity, StorageMode mode, bool pooled);

    MemoryManager* owner_          = nullptr;
    void*          native_buffer_  = nullptr;  // retained id<MTLBuffer> bridged pointer
    void*          cpu_ptr_        = nullptr;
    size_t         requested_size_ = 0;
    size_t         capacity_       = 0;
    StorageMode    mode_           = StorageMode::Shared;
    bool           pooled_         = false;
};

class MemoryManager {
public:
    explicit MemoryManager(void* mtl_device_handle);
    ~MemoryManager();

    MemoryManager(const MemoryManager&)            = delete;
    MemoryManager& operator=(const MemoryManager&) = delete;

    // Acquires a buffer from the persistent pool (or allocates a new power-of-two bucket).
    BufferHandle acquire(size_t bytes, StorageMode mode = StorageMode::Shared);

    // Zero-copy wraps an existing page-aligned host allocation (must outlive handle).
    BufferHandle wrap_nocopy(void* host_ptr, size_t bytes);

    // Releases all idle pooled buffers back to the OS.
    void trim_pool();

    struct PoolStats {
        uint64_t allocations    = 0;
        uint64_t pool_hits      = 0;
        uint64_t pool_misses    = 0;
        size_t   idle_bytes     = 0;
        size_t   active_bytes   = 0;
    };

    PoolStats stats() const;

private:
    friend class BufferHandle;
    void release_buffer(void* native_buffer, size_t capacity, StorageMode mode, bool pooled);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace metalav1
