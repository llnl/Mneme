#include "llvm/core.h"
#include <mneme/MnemeAnnotation.hpp>
#include <mneme/MnemePython.hpp>
#include <mneme/MnemeSnapshotFormat.hpp>

using namespace mneme;

namespace {
// Name and Shape borrow snapshot storage. Data is only set for host snapshots.
struct ArrayView {
  const char *Name;
  size_t NameSize;
  const uint64_t *Shape;
  size_t Rank;
  uint64_t Offset;
  uintptr_t Address;
  const uint8_t *Data;
  const char *DType;
};

ArrayView describe(void *Address, const NamedView &View,
                   const uint8_t *Data = nullptr) {
  return {View.Name.data(), View.Name.size(), View.Shape.data(),
          View.Shape.size(), View.Offset,
          reinterpret_cast<uintptr_t>(Address) + View.Offset, Data,
          builtinTypeName(View.DType)};
}

struct HostSnapshot {
  Snapshot<Vendor> State;
  std::vector<ArrayView> Arrays;
};
} // namespace

extern "C" {
API_EXPORT(HostSnapshot *)
MnemePy_openHostSnapshot(const char *Kernel, const char *File, const char *Base,
                         const ArrayView **Arrays, size_t *Count) {
  auto Reader = SnapshotFormatRegistry<Vendor>::open(File);
  if (Reader->requiresBaseSnapshot() && !Base)
    return nullptr;

  auto Host = std::make_unique<HostSnapshot>();
  Host->State =
      Reader->read(Kernel, BaseSnapshotSource<Vendor>(Base ? Base : ""));
  for (const auto &[Address, Blob] : Host->State.DeviceMemory) {
    for (const auto &View : Blob.getNamedViews()) {
      Host->Arrays.push_back(
          describe(Address, View, Blob.getHostData() + View.Offset));
    }
  }
  *Arrays = Host->Arrays.data();
  *Count = Host->Arrays.size();
  return Host.release();
}

API_EXPORT(void) MnemePy_closeHostSnapshot(HostSnapshot *Host) { delete Host; }

// Query the count first, then fill the caller's descriptor array.
API_EXPORT(size_t)
MnemePy_replayArrays(MnemeDeviceMemStateRef State, ArrayView *Arrays,
                     size_t Capacity) {
  size_t Count = 0;
  for (const auto &[Address, Blob] : State->getDeviceMemory()) {
    for (const auto &View : Blob.getNamedViews()) {
      if (Count < Capacity)
        Arrays[Count] = describe(Address, View);
      ++Count;
    }
  }
  return Count;
}

API_EXPORT(bool)
MnemePy_copyReplayArray(MnemeDeviceMemStateRef State, uintptr_t Base,
                        uint64_t Offset, void *Destination, size_t Bytes) {
  const auto &Memory = State->getDeviceMemory();
  auto It = Memory.find(reinterpret_cast<void *>(Base));
  if (It == Memory.end() || Offset > It->second.getSize() ||
      Bytes > It->second.getSize() - Offset)
    return false;
  auto *Source = static_cast<uint8_t *>(It->second.getBlobAddr()) + Offset;
  auto Error = DeviceVendorTraits::DeviceErrorCheck(
      DeviceVendorTraits::DeviceCopy(Destination, Source, Bytes,
                                     DeviceVendorTraits::MemcpyDeviceToHostKind()));
  return !Error;
}

// Transfer the input that reset() copies to the launch address, independently
// of the live output and the recorded epilogue.
API_EXPORT(bool)
MnemePy_transferReplayInput(MnemeDeviceMemStateRef State, uintptr_t Base,
                            uint64_t Offset, void *Host, size_t Bytes,
                            bool Write) {
  if (!State->asPrologue())
    return false;
  const auto &Memory = State->getDeviceMemory();
  auto It = Memory.find(reinterpret_cast<void *>(Base));
  if (It == Memory.end() || Offset > It->second.getSize() ||
      Bytes > It->second.getSize() - Offset)
    return false;
  auto *Input = static_cast<uint8_t *>(It->second.getDeviceData()) + Offset;
  auto Error = Write ? DeviceVendorTraits::DeviceCopy(
                           Input, Host, Bytes,
                           DeviceVendorTraits::MemcpyHostToDeviceKind())
                     : DeviceVendorTraits::DeviceCopy(
                           Host, Input, Bytes,
                           DeviceVendorTraits::MemcpyDeviceToHostKind());
  return !DeviceVendorTraits::DeviceErrorCheck(Error);
}
}
