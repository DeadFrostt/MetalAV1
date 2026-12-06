#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metalav1/memory_manager.h"

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace metalav1 {

namespace {

size_t round_up_bucket(size_t bytes) {
    size_t cap = std::max<size_t>(bytes, 4096);
    // Next power of two (or 256 KiB granularity above 4 MiB to limit memory waste)
    if (cap <= (4u << 20)) {
        size_t p = 4096;
        while (p < cap) p <<= 1;
        return p;
    }
    const size_t align = 256u << 10;
    return (cap + align - 1) & ~(align - 1);
}

uint64_t bucket_key(size_t capacity, StorageMode mode) {
    return (static_cast<uint64_t>(capacity) << 1) | static_cast<uint64_t>(mode == StorageMode::Private ? 1u : 0u);
}

}  // namespace

BufferHandle::BufferHandle(MemoryManager* owner, void* native_buffer, void* cpu_ptr,
                           size_t requested_size, size_t capacity, StorageMode mode, bool pooled)
    : owner_(owner),
      native_buffer_(native_buffer),
      cpu_ptr_(cpu_ptr),
      requested_size_(requested_size),
      capacity_(capacity),
      mode_(mode),
      pooled_(pooled) {}

BufferHandle::~BufferHandle() {
    reset();
}

BufferHandle::BufferHandle(BufferHandle&& other) noexcept
    : owner_(other.owner_),
      native_buffer_(other.native_buffer_),
      cpu_ptr_(other.cpu_ptr_),
      requested_size_(other.requested_size_),
      capacity_(other.capacity_),
      mode_(other.mode_),
      pooled_(other.pooled_) {
    other.owner_          = nullptr;
    other.native_buffer_  = nullptr;
    other.cpu_ptr_        = nullptr;
    other.requested_size_ = 0;
    other.capacity_       = 0;
    other.pooled_         = false;
}

BufferHandle& BufferHandle::operator=(BufferHandle&& other) noexcept {
    if (this != &other) {
        reset();
        owner_          = other.owner_;
        native_buffer_  = other.native_buffer_;
        cpu_ptr_        = other.cpu_ptr_;
        requested_size_ = other.requested_size_;
        capacity_       = other.capacity_;
        mode_           = other.mode_;
        pooled_         = other.pooled_;

        other.owner_          = nullptr;
        other.native_buffer_  = nullptr;
        other.cpu_ptr_        = nullptr;
        other.requested_size_ = 0;
        other.capacity_       = 0;
        other.pooled_         = false;
    }
    return *this;
}

void BufferHandle::reset() {
    if (native_buffer_ != nullptr) {
        if (owner_ != nullptr) {
            owner_->release_buffer(native_buffer_, capacity_, mode_, pooled_);
        } else {
            CFBridgingRelease(native_buffer_);
        }
        owner_          = nullptr;
        native_buffer_  = nullptr;
        cpu_ptr_        = nullptr;
        requested_size_ = 0;
        capacity_       = 0;
        pooled_         = false;
    }
}

struct MemoryManager::Impl {
    id<MTLDevice> device = nil;
    mutable std::mutex mutex;
    std::unordered_map<uint64_t, std::vector<void*>> free_buckets;
    PoolStats stats{};

    explicit Impl(void* dev) : device((__bridge id<MTLDevice>)dev) {}

    ~Impl() {
        for (auto& kv : free_buckets) {
            for (void* ptr : kv.second) {
                CFBridgingRelease(ptr);
            }
        }
        free_buckets.clear();
    }
};

MemoryManager::MemoryManager(void* mtl_device_handle)
    : impl_(std::make_unique<Impl>(mtl_device_handle)) {}

MemoryManager::~MemoryManager() = default;

BufferHandle MemoryManager::acquire(size_t bytes, StorageMode mode) {
    if (bytes == 0 || impl_->device == nil) {
        return {};
    }

    const size_t capacity = round_up_bucket(bytes);
    const uint64_t key    = bucket_key(capacity, mode);

    void* retained_buf = nullptr;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        auto it = impl_->free_buckets.find(key);
        if (it != impl_->free_buckets.end() && !it->second.empty()) {
            retained_buf = it->second.back();
            it->second.pop_back();
            impl_->stats.pool_hits++;
            impl_->stats.idle_bytes -= capacity;
            impl_->stats.active_bytes += capacity;
        }
    }

    if (retained_buf == nullptr) {
        @autoreleasepool {
            MTLResourceOptions opts = (mode == StorageMode::Private)
                                          ? MTLResourceStorageModePrivate
                                          : MTLResourceStorageModeShared;
            id<MTLBuffer> buf = [impl_->device newBufferWithLength:capacity options:opts];
            if (buf == nil) {
                return {};
            }
            retained_buf = (void*)CFBridgingRetain(buf);
        }
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->stats.allocations++;
        impl_->stats.pool_misses++;
        impl_->stats.active_bytes += capacity;
    }

    id<MTLBuffer> mtl_buf = (__bridge id<MTLBuffer>)retained_buf;
    void* cpu_ptr         = (mode == StorageMode::Shared) ? [mtl_buf contents] : nullptr;

    return BufferHandle(this, retained_buf, cpu_ptr, bytes, capacity, mode, true);
}

BufferHandle MemoryManager::wrap_nocopy(void* host_ptr, size_t bytes) {
    if (host_ptr == nullptr || bytes == 0 || impl_->device == nil) {
        return {};
    }

    void* retained_buf = nullptr;
    @autoreleasepool {
        id<MTLBuffer> buf = [impl_->device newBufferWithBytesNoCopy:host_ptr
                                                             length:bytes
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
        if (buf == nil) {
            return {};
        }
        retained_buf = (void*)CFBridgingRetain(buf);
    }

    return BufferHandle(this, retained_buf, host_ptr, bytes, bytes, StorageMode::Shared, false);
}

void MemoryManager::release_buffer(void* native_buffer, size_t capacity, StorageMode mode, bool pooled) {
    if (native_buffer == nullptr) {
        return;
    }
    if (!pooled) {
        CFBridgingRelease(native_buffer);
        return;
    }

    const uint64_t key = bucket_key(capacity, mode);
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->stats.active_bytes >= capacity) {
        impl_->stats.active_bytes -= capacity;
    }
    // Keep up to 16 buffers per bucket to avoid unbounded idle growth.
    auto& vec = impl_->free_buckets[key];
    if (vec.size() < 16) {
        vec.push_back(native_buffer);
        impl_->stats.idle_bytes += capacity;
    } else {
        CFBridgingRelease(native_buffer);
    }
}

void MemoryManager::trim_pool() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    for (auto& kv : impl_->free_buckets) {
        for (void* ptr : kv.second) {
            CFBridgingRelease(ptr);
        }
        kv.second.clear();
    }
    impl_->stats.idle_bytes = 0;
}

MemoryManager::PoolStats MemoryManager::stats() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->stats;
}

}  // namespace metalav1
