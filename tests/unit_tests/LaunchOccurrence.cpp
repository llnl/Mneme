#include "mneme/MnemeLaunchOccurrence.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <thread>

int main() {
  mneme::LaunchOccurrenceCounters Counters(2);
  auto First = Counters.observe(0, 123);
  auto OtherDevice = Counters.observe(1, 0);
  auto UnknownDevice = Counters.observe(std::nullopt, 0);
  if (First.Id != 1 || First.DeviceId != 0 || First.StreamHandle != 123 ||
      OtherDevice.Id != 1 || OtherDevice.DeviceId != 1 ||
      UnknownDevice.Id != 1 || UnknownDevice.DeviceId ||
      Counters.observe(2, 0).Id != 2) {
    std::cerr << "Launch counters must be independent for each device\n";
    return 1;
  }

  constexpr size_t ThreadCount = 4;
  constexpr size_t LaunchesPerThread = 100;
  std::array<std::thread, ThreadCount> Threads;
  std::array<uint64_t, ThreadCount * LaunchesPerThread> Ids;
  for (size_t T = 0; T < ThreadCount; ++T) {
    Threads[T] = std::thread([&, T] {
      for (size_t I = 0; I < LaunchesPerThread; ++I)
        Ids[T * LaunchesPerThread + I] = Counters.observe(0, 0).Id;
    });
  }
  for (auto &Thread : Threads)
    Thread.join();
  std::sort(Ids.begin(), Ids.end());
  for (size_t I = 0; I < Ids.size(); ++I) {
    if (Ids[I] != First.Id + I + 1) {
      std::cerr << "Concurrent observations must assign consecutive IDs\n";
      return 1;
    }
  }
}
