#pragma once

#include "diff_scatter.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <llvm/ADT/StringRef.h>
#include <mneme/DeviceTraits.hpp>
#include <mneme/MnemeLogger.hpp>

namespace mneme::python {

// Copies host bytes to device memory through a pinned buffer. Whole blobs go
// over in bulk; scattered ranges are batched and written by one kernel per
// flush.
template <DeviceVendors V> class StagedUploader {
  using RT = DeviceTraits<V>;

  const size_t BufferSize;
  void *Staging = nullptr;
  void *DeviceBatch = nullptr;
  size_t PayloadSize = 0;
  uint32_t RangeCount = 0;

  // Device descriptors use 32-bit offsets within a batch. Their destination
  // pointers still address the full allocation.
  size_t batchCapacity() const {
    return std::min<size_t>(BufferSize, UINT32_MAX) / alignof(DiffRange) *
           alignof(DiffRange);
  }

  static void check(typename RT::DeviceError_t Status) {
    if (auto Error = RT::DeviceErrorCheck(Status))
      LOG_FATAL("Loading snapshot: {}", *Error);
  }

  uint8_t *staging() {
    if (!Staging)
      check(RT::mallocPinned(&Staging, BufferSize));
    return static_cast<uint8_t *>(Staging);
  }

public:
  // A batch then holds many scattered pieces, each up to 4 KiB plus its
  // record.
  static constexpr size_t MinBufferSize = 64 << 10;

  explicit StagedUploader(size_t BufferSize) : BufferSize(BufferSize) {
    if (BufferSize < MinBufferSize)
      LOG_FATAL("Snapshot buffer size {} is below the minimum of {} bytes",
                BufferSize, MinBufferSize);
  }

  ~StagedUploader() {
    if (RangeCount)
      LOG_FATAL("Scattered ranges were queued but never flushed");
    if (DeviceBatch)
      (void)RT::DeviceFree(DeviceBatch);
    if (Staging)
      (void)RT::freePinned(Staging);
  }

  StagedUploader(const StagedUploader &) = delete;
  StagedUploader &operator=(const StagedUploader &) = delete;

  void copy(void *Destination, llvm::StringRef Bytes) {
    // Queued ranges still occupy the pinned buffer this copy reuses.
    flush();
    auto *Host = staging();

    // stream each chunk into the pinned buffer
    auto *Dst = static_cast<uint8_t *>(Destination);
    while (!Bytes.empty()) {
      auto Chunk = Bytes.take_front(BufferSize);
      std::memcpy(Host, Chunk.data(), Chunk.size());
      check(RT::DeviceCopy(Dst, Host, Chunk.size(),
                           RT::MemcpyHostToDeviceKind()));
      Dst += Chunk.size();
      Bytes = Bytes.drop_front(Chunk.size());
    }
  }

  // Queues a range for the next flush. Ranges must be disjoint.
  void addScattered(void *Destination, llvm::StringRef Bytes) {
    const size_t Capacity = batchCapacity();
    // Keep large contiguous writes on the bulk-copy path.
    if (Bytes.size() >= Capacity) {
      copy(Destination, Bytes);
      return;
    }

    auto *Dst = static_cast<uint8_t *>(Destination);
    auto *Host = staging();
    while (!Bytes.empty()) {
      size_t Free = Capacity - PayloadSize - RangeCount * sizeof(DiffRange);
      if (Free <= sizeof(DiffRange)) {
        flush();
        Free = Capacity;
      }
      // Bound the work per group even when a range spans many device pages.
      auto Chunk =
          Bytes.take_front(std::min<size_t>(4096, Free - sizeof(DiffRange)));
      DiffRange Range{Dst, static_cast<uint32_t>(PayloadSize),
                      static_cast<uint32_t>(Chunk.size())};
      std::memcpy(Host + PayloadSize, Chunk.data(), Chunk.size());
      PayloadSize += Chunk.size();
      ++RangeCount;
      std::memcpy(Host + Capacity - RangeCount * sizeof(DiffRange), &Range,
                  sizeof(Range));
      Dst += Chunk.size();
      Bytes = Bytes.drop_front(Chunk.size());
    }
  }

  // Writes every queued range to device memory.
  void flush() {
    if (!RangeCount)
      return;
    const size_t Capacity = batchCapacity();
    const size_t TableSize = RangeCount * sizeof(DiffRange);
    const size_t Alignment = alignof(DiffRange);
    const size_t TableOffset =
        (PayloadSize + Alignment - 1) / Alignment * Alignment;
    // The payload grows from the front and descriptors from the back. Close
    // the gap before transferring a partially filled batch.
    auto *Host = staging();
    std::memmove(Host + TableOffset, Host + Capacity - TableSize, TableSize);
    if (!DeviceBatch)
      check(RT::DeviceMalloc(&DeviceBatch, Capacity));
    // Both operations use the default stream, so a later upload can safely
    // reuse DeviceBatch after this scatter.
    check(RT::DeviceCopy(DeviceBatch, Staging, TableOffset + TableSize,
                         RT::MemcpyHostToDeviceKind()));
    auto *Device = static_cast<uint8_t *>(DeviceBatch);
    scatterDiff(Device,
                reinterpret_cast<const DiffRange *>(Device + TableOffset),
                RangeCount);
    PayloadSize = 0;
    RangeCount = 0;
  }
};

} // namespace mneme::python
