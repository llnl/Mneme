#pragma once

#include "staged_uploader.hpp"
#include <mneme/MnemeReplay.hpp>

namespace mneme::python {

namespace detail {

template <DeviceVendors V>
void check(typename DeviceTraits<V>::DeviceError_t Status) {
  if (auto Error = DeviceTraits<V>::DeviceErrorCheck(Status))
    LOG_FATAL("Loading snapshot: {}", *Error);
}

template <DeviceVendors V> void copyDevice(void *Dst, void *Src, size_t Size) {
  using RT = DeviceTraits<V>;
  if (Size)
    check<V>(RT::DeviceCopy(Dst, Src, Size, RT::MemcpyDeviceToDeviceKind()));
}

// Stores blobs in device memory through the uploader, which batches diff
// ranges into a few transfers.
template <DeviceVendors V> class DeviceSink final : public BlobSink<V> {
  using Blob = MnemeMemoryBlob<V>;
  StagedUploader<V> &Uploader;
  BlobsByAddress<V> &DeviceMemory;

public:
  DeviceSink(StagedUploader<V> &Uploader, BlobsByAddress<V> &DeviceMemory)
      : Uploader(Uploader), DeviceMemory(DeviceMemory) {}

  Blob &create(const BlobHeader &H) override {
    return DeviceMemory
        .try_emplace(H.DevAddr, H.ActualSize, nullptr, H.Size,
                     MemoryLocation::Device)
        .first->second;
  }

  void write(Blob &B, llvm::StringRef Contents) override {
    Uploader.copy(B.getDeviceData(), Contents);
  }

  void writeScattered(llvm::ArrayRef<RangeWrite<V>> Writes) override {
    // Consecutive writes usually target the same blob, and looking up its
    // device address for each of millions of ranges is measurable.
    Blob *Target = nullptr;
    uint8_t *Base = nullptr;
    for (const auto &W : Writes) {
      if (W.Target != Target) {
        Target = W.Target;
        Base = static_cast<uint8_t *>(Target->getDeviceData());
      }
      Uploader.addScattered(Base + W.Offset, W.Bytes);
    }
  }
};

// Stores prologue blobs in device memory, but only in commit(), once the
// recorded addresses are reserved; allocating earlier could take one of them.
template <DeviceVendors V> class PrologueSink final : public BlobSink<V> {
  using Blob = MnemeMemoryBlob<V>;
  BlobsByAddress<V> &DeviceMemory;
  std::vector<std::pair<Blob *, llvm::StringRef>> Payloads;

public:
  explicit PrologueSink(BlobsByAddress<V> &DeviceMemory)
      : DeviceMemory(DeviceMemory) {}

  Blob &create(const BlobHeader &H) override {
    return DeviceMemory.try_emplace(H.DevAddr, H).first->second;
  }

  void write(Blob &B, llvm::StringRef Contents) override {
    Payloads.emplace_back(&B, Contents);
  }

  void writeScattered(llvm::ArrayRef<RangeWrite<V>>) override {
    LOG_FATAL("A diff cannot serve as a prologue");
  }

  void commit(StagedUploader<V> &Uploader) {
    for (auto &[B, Contents] : Payloads) {
      B->allocateDeviceData();
      Uploader.copy(B->getDeviceData(), Contents);
      copyDevice<V>(B->getBlobAddr(), B->getDeviceData(), Contents.size());
    }
  }
};

template <DeviceVendors V>
void readDevice(StagedUploader<V> &Uploader, const SnapshotReader<V> &Reader,
                Snapshot<V> &Snap) {
  DeviceSink<V> Sink(Uploader, Snap.DeviceMemory);
  Reader.readInto(Snap, Sink);
  Uploader.flush();
}

template <DeviceVendors V> Snapshot<V> clone(const PrologueState<V> &Pro) {
  Snapshot<V> Snap;
  const auto &K = Pro.kernelInfo();
  Snap.KInfo = std::make_shared<KernelInfo>(K.getName());
  Snap.KInfo->KernelArgSizes = K.KernelArgSizes;
  Snap.KInfo->ArgData.resize(K.ArgData.size());

  // copy arg data into clone
  for (size_t I = 0; I < K.ArgData.size(); ++I) {
    const char *P = reinterpret_cast<const char *>(K.ArgData[I].get());
    Snap.KInfo->setArgData(P, I);
  }

  // copy globals into clone
  for (const auto &[Name, G] : Pro.getGlobalVars()) {
    auto &Copy =
        Snap.GlobalVars.try_emplace(Name, G.DevAddr, G.VarSize).first->second;
    std::memcpy(Copy.HostAddr, G.HostAddr, G.VarSize);
  }

  // copy data d-to-d into clone
  for (const auto &[Addr, B] : Pro.getDeviceMemory()) {
    auto &Copy = Snap.DeviceMemory
                     .try_emplace(Addr, B.getActualSize(), nullptr, B.getSize(),
                                  MemoryLocation::Device)
                     .first->second;
    copyDevice<V>(Copy.getDeviceData(), B.getDeviceData(), B.getSize());
  }

  return Snap;
}

} // namespace detail

template <DeviceVendors V>
std::unique_ptr<PrologueState<V>>
loadPrologue(StagedUploader<V> &Uploader, const char *Name, const char *File) {
  auto Reader = SnapshotFormatRegistry<V>::open(File);
  if (Reader->requiresBaseSnapshot())
    LOG_FATAL("A diff cannot serve as a prologue");

  Snapshot<V> Snap;
  Snap.KInfo = std::make_shared<KernelInfo>(Name);

  detail::PrologueSink<V> Sink(Snap.DeviceMemory);
  Reader->readInto(Snap, Sink);

  auto Pro = std::make_unique<PrologueState<V>>(std::move(Snap));
  Pro->mapRecordedAddresses();
  Sink.commit(Uploader);

  return Pro;
}

template <DeviceVendors V>
std::unique_ptr<EpilogueState<V>>
loadEpilogue(StagedUploader<V> &Uploader, const char *Name, const char *File,
             const char *BaseFile, const PrologueState<V> *Pro) {
  using Registry = SnapshotFormatRegistry<V>;
  auto Reader = Registry::open(File);
  Snapshot<V> Snap;
  if (Reader->requiresBaseSnapshot() && Pro) {
    // clone the prologue d-to-d to be faster
    // then construct diff on device
    Snap = detail::clone(*Pro);
  } else {
    Snap.KInfo = std::make_shared<KernelInfo>(Name);
    if (Reader->requiresBaseSnapshot()) {
      if (!BaseFile)
        LOG_FATAL("A diff epilogue requires a base prologue");

      auto Base = Registry::open(BaseFile);
      if (Base->requiresBaseSnapshot())
        LOG_FATAL("A diff cannot serve as a prologue");
      detail::readDevice(Uploader, *Base, Snap);
    }
  }

  detail::readDevice(Uploader, *Reader, Snap);
  return std::make_unique<EpilogueState<V>>(std::move(Snap));
}

// CUDA can return from a device-to-device copy before it completes.
template <DeviceVendors V> void finishLoads() {
  detail::check<V>(DeviceTraits<V>::DeviceStreamSynchronize(nullptr));
}

} // namespace mneme::python
