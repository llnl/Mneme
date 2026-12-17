#include "llvm/core.h"
#include <mneme/MnemePython.hpp>
#include <mneme/MnemeSnapshotFormat.hpp>

using namespace mneme;

namespace {
const char *numpyDType(BuiltinDType Type) {
  switch (Type) {
  case BuiltinDType::U8:
    return "uint8";
  case BuiltinDType::U16:
    return "uint16";
  case BuiltinDType::U32:
    return "uint32";
  case BuiltinDType::U64:
    return "uint64";
  case BuiltinDType::I8:
    return "int8";
  case BuiltinDType::I16:
    return "int16";
  case BuiltinDType::I32:
    return "int32";
  case BuiltinDType::I64:
    return "int64";
  case BuiltinDType::F16:
    return "float16";
  case BuiltinDType::F32:
    return "float32";
  case BuiltinDType::F64:
    return "float64";
  }
  return nullptr;
}

// Name, Shape and Data borrow storage from HostSnapshot.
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
          {View.Name.data(), View.Name.size(), View.Shape.data(),
           View.Shape.size(), View.Offset,
           reinterpret_cast<uintptr_t>(Address) + View.Offset,
           Blob.getHostData() + View.Offset, numpyDType(View.DType)});
    }
  }
  *Arrays = Host->Arrays.data();
  *Count = Host->Arrays.size();
  return Host.release();
}

API_EXPORT(void) MnemePy_closeHostSnapshot(HostSnapshot *Host) { delete Host; }
}
