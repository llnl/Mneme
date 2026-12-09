#pragma once

#include "diff_scatter.hpp"
#include <mneme/MnemeReplay.hpp>

namespace mneme::python {

template <DeviceVendors V> class StateLoader {
  using RT = DeviceTraits<V>;
  using Blob = MnemeMemoryBlob<V>;
  using Registry = SnapshotFormatRegistry<V>;

  const size_t BufferSize;
  void *Staging = nullptr;
  void *DeviceBatch = nullptr;
  size_t PayloadSize = 0;
  uint32_t PatchCount = 0;
  uintptr_t PreviousEnd = 0;

  // Device descriptors use 32-bit offsets within a batch. Their destination
  // pointers still address the full allocation.
  size_t batchCapacity() const {
    return std::min<size_t>(BufferSize, UINT32_MAX) / alignof(DiffPatch) *
           alignof(DiffPatch);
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

  void upload(void *Destination, llvm::StringRef Bytes) {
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

  void flushDiff() {
    if (!PatchCount)
      return;
    const size_t Capacity = batchCapacity();
    const size_t TableSize = PatchCount * sizeof(DiffPatch);
    const size_t Alignment = alignof(DiffPatch);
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
                reinterpret_cast<const DiffPatch *>(Device + TableOffset),
                PatchCount);
    PayloadSize = 0;
    PatchCount = 0;
  }

  void uploadDiff(uint8_t *Dst, llvm::StringRef Data) {
    const size_t Capacity = batchCapacity();
    // Keep large contiguous writes on the bulk-copy path. This also supports
    // staging buffers too small to hold a descriptor and one byte.
    if (Capacity <= sizeof(DiffPatch) || Data.size() >= Capacity) {
      flushDiff();
      upload(Dst, Data);
      return;
    }

    // The writer emits disjoint ranges in ascending order. Flush on a
    // backwards move so overlapping input retains file-order semantics.
    if (PatchCount && reinterpret_cast<uintptr_t>(Dst) < PreviousEnd)
      flushDiff();
    PreviousEnd = reinterpret_cast<uintptr_t>(Dst) + Data.size();

    auto *Host = staging();
    while (!Data.empty()) {
      size_t Free = Capacity - PayloadSize - PatchCount * sizeof(DiffPatch);
      if (Free <= sizeof(DiffPatch)) {
        flushDiff();
        Free = Capacity;
      }
      // Bound the work per group even when a range spans many device pages.
      auto Chunk =
          Data.take_front(std::min<size_t>(4096, Free - sizeof(DiffPatch)));
      DiffPatch Patch{Dst, static_cast<uint32_t>(PayloadSize),
                      static_cast<uint32_t>(Chunk.size())};
      std::memcpy(Host + PayloadSize, Chunk.data(), Chunk.size());
      PayloadSize += Chunk.size();
      ++PatchCount;
      std::memcpy(Host + Capacity - PatchCount * sizeof(DiffPatch), &Patch,
                  sizeof(Patch));
      Dst += Chunk.size();
      Data = Data.drop_front(Chunk.size());
    }
  }

  static void copyDevice(void *Dst, void *Src, size_t Size) {
    if (Size)
      check(RT::DeviceCopy(Dst, Src, Size, RT::MemcpyDeviceToDeviceKind()));
  }

  // Stores blobs in device memory. Diff ranges are batched into a few
  // transfers.
  class DeviceSink final : public BlobSink<V> {
    StateLoader &Loader;
    BlobsByAddress<V> &DeviceMemory;

  public:
    DeviceSink(StateLoader &Loader, BlobsByAddress<V> &DeviceMemory)
        : Loader(Loader), DeviceMemory(DeviceMemory) {}

    Blob &create(const BlobHeader &H) override {
      return DeviceMemory
          .try_emplace(H.DevAddr, H.ActualSize, nullptr, H.Size,
                       MemoryLocation::Device)
          .first->second;
    }

    void write(Blob &B, llvm::StringRef Contents) override {
      Loader.upload(B.getDeviceData(), Contents);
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
        Loader.uploadDiff(Base + W.Offset, W.Bytes);
      }
      Loader.flushDiff();
    }
  };

  // Stores prologue blobs in device memory, but only in commit(), once the
  // recorded addresses are reserved; allocating earlier could take one of them.
  class PrologueSink final : public BlobSink<V> {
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

    void commit(StateLoader &Loader) {
      for (auto &[B, Contents] : Payloads) {
        B->allocateDeviceData();
        Loader.upload(B->getDeviceData(), Contents);
        copyDevice(B->getBlobAddr(), B->getDeviceData(), Contents.size());
      }
    }
  };

  void readDevice(const SnapshotReader<V> &Reader, Snapshot<V> &Snap) {
    DeviceSink Sink(*this, Snap.DeviceMemory);
    Reader.readInto(Snap, Sink);
  }

  static Snapshot<V> clone(const PrologueState<V> &Pro) {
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
                       .try_emplace(Addr, B.getActualSize(), nullptr,
                                    B.getSize(), MemoryLocation::Device)
                       .first->second;
      copyDevice(Copy.getDeviceData(), B.getDeviceData(), B.getSize());
    }

    return Snap;
  }

public:
  explicit StateLoader(size_t BufferSize) : BufferSize(BufferSize) {
    if (!BufferSize)
      LOG_FATAL("Snapshot buffer size must be positive");
  }

  ~StateLoader() {
    if (DeviceBatch)
      (void)RT::DeviceFree(DeviceBatch);
    if (Staging)
      (void)RT::freePinned(Staging);
  }

  StateLoader(const StateLoader &) = delete;
  StateLoader &operator=(const StateLoader &) = delete;

  std::unique_ptr<PrologueState<V>> prologue(const char *Name,
                                             const char *File) {
    auto Reader = Registry::open(File);
    if (Reader->requiresBaseSnapshot())
      LOG_FATAL("A diff cannot serve as a prologue");

    Snapshot<V> Snap;
    Snap.KInfo = std::make_shared<KernelInfo>(Name);

    PrologueSink Sink(Snap.DeviceMemory);
    Reader->readInto(Snap, Sink);

    auto Pro = std::make_unique<PrologueState<V>>(std::move(Snap));
    Pro->mapRecordedAddresses();
    Sink.commit(*this);

    return Pro;
  }

  std::unique_ptr<EpilogueState<V>> epilogue(const char *Name, const char *File,
                                             const char *BaseFile,
                                             const PrologueState<V> *Pro) {
    auto Reader = Registry::open(File);
    Snapshot<V> Snap;
    if (Reader->requiresBaseSnapshot() && Pro) {
      // clone the prologue d-to-d to be faster
      // then construct diff on device
      Snap = clone(*Pro);
    } else {
      Snap.KInfo = std::make_shared<KernelInfo>(Name);
      if (Reader->requiresBaseSnapshot()) {
        if (!BaseFile)
          LOG_FATAL("A diff epilogue requires a base prologue");

        auto Base = Registry::open(BaseFile);
        if (Base->requiresBaseSnapshot())
          LOG_FATAL("A diff cannot serve as a prologue");
        readDevice(*Base, Snap);
      }
    }

    readDevice(*Reader, Snap);
    return std::make_unique<EpilogueState<V>>(std::move(Snap));
  }

  // CUDA can return from a device-to-device copy before it completes.
  void finish() const { check(RT::DeviceStreamSynchronize(nullptr)); }
};
} // namespace mneme::python
