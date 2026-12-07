#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace mneme {

/* Used to count counter launch occurrences by device and stream.
  Uses std::memory_order_relaxed atomic as it gives atomicity and a
  valid increment (no duplicates). It does not guarrantee exact order
  since it does not sync.
  This is ideal for our use case since we don't want to add a sync overhead
  every kernel launch.
*/

struct LaunchOccurrence {
  std::optional<int> DeviceId;
  uint64_t Id;
  std::uintptr_t StreamHandle;
};

class LaunchOccurrenceCounters {
  const size_t DeviceCount;
  std::unique_ptr<std::atomic<uint64_t>[]> Counters;
  std::atomic<uint64_t> UnknownDevice{0}; // avoid errors with device detection

public:
  explicit LaunchOccurrenceCounters(size_t DeviceCount)
      : DeviceCount(DeviceCount),
        Counters(std::make_unique<std::atomic<uint64_t>[]>(DeviceCount)) {
    
    for (size_t I = 0; I < DeviceCount; ++I)
      Counters[I].store(0, std::memory_order_relaxed); // use memory_order_relaxed to avoid performance hits
  }

  LaunchOccurrence observe(std::optional<int> Device, std::uintptr_t Stream) {
    if (!Device || *Device < 0 || static_cast<size_t>(*Device) >= DeviceCount)
      return {std::nullopt,
              UnknownDevice.fetch_add(1, std::memory_order_relaxed) + 1,
              Stream};
    
    return {Device, 
            Counters[*Device].fetch_add(1, std::memory_order_relaxed) + 1,
            Stream};
  }
};

} // namespace mneme
