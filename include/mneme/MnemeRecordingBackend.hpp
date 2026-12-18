#pragma once

#include "mneme/MnemeConfig.hpp"
#include "mneme/MnemeKernelInfo.hpp"
#include "mneme/MnemeLaunchTimer.hpp"
#include "mneme/MnemeLogger.hpp"
#include "mneme/MnemeManagedPlacement.hpp"
#include "mneme/MnemeMemory.hpp"
#include "mneme/MnemePageManager.hpp"
#include "mneme/MnemeRecordScope.hpp"
#include "mneme/MnemeRecorderBackend.hpp"
#include "mneme/MnemeSnapshot.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>

namespace mneme {

template <DeviceVendors VendorTypes>
class RecordingBackend final : public RecorderBackend<VendorTypes> {
  using Base = RecorderBackend<VendorTypes>;
  using MnemeDeviceRT = typename Base::MnemeDeviceRT;
  using DeviceError_t = typename Base::DeviceError_t;
  using DeviceStream_t = typename Base::DeviceStream_t;
  using StartedTiming = typename LaunchTimer<VendorTypes>::StartedTiming;

  RecorderRuntimeFunctions<VendorTypes> Runtime;
  std::unique_ptr<LaunchTimer<VendorTypes>> Timer;
  RecordDatabase DB;
  std::unordered_map<std::string, void *> NamedAllocations;
  BlobsByAddress<VendorTypes> AllocatedBlobs;
  // Allocations served by the vendor runtime (pinned, pitched, stream-ordered,
  // managed where Mneme cannot place it, ...). They are not captured, but the
  // application may release them with the device free, which must then be
  // forwarded.
  llvm::DenseSet<void *> PassthroughAllocs;
  // Managed allocations that the vendor runtime made at an address Mneme
  // chose, with the mapping the runtime made for each. They are captured like
  // Mneme's own blobs, but the runtime keeps owning and releasing their memory.
  llvm::DenseMap<void *, ManagedMapping> ManagedBlobs;
  std::unique_ptr<PageManager<VendorTypes>> PM;
  std::unique_ptr<DeviceChunkSource<VendorTypes>> DeviceChunks;
  std::unique_ptr<ChunkAllocator> DevicePacker;
  // Address space for the mappings behind managed allocations; null unless
  // managed allocations can be placed.
  std::unique_ptr<ReservedChunkSource<VendorTypes>> ReservedChunks;
  std::unique_ptr<ChunkAllocator> ReservedPacker;
  bool WarnedUnpacked = false;

  // The exit handler that drains the timer is registered on the first timed
  // launch, after the device runtime has initialized, so it runs before the
  // runtime's own exit handlers tear it down.
  inline static RecordingBackend *TimedBackend = nullptr;

  // NOTE: We only keep track of the first time we set the device id. Once we
  // create the allocator we assume that the allocations go to the same device.
  int DeviceID = -1;

  static LaunchOccurrence observeLaunch(DeviceStream_t Stream) {
    // lambda in static instance so getDeviceCount is not
    // called every time
    static LaunchOccurrenceCounters Counters([] {
      int Count = 0;
      auto Result = MnemeDeviceRT::getDeviceCount(Count);
      return Result == MnemeDeviceRT::DeviceSuccess ? Count : 0;
    }());
    
    int Device = 0;
    auto Result = MnemeDeviceRT::getLaunchDevice(Stream, Device);
    return Counters.observe(
        Result == MnemeDeviceRT::DeviceSuccess ? std::optional<int>(Device)
                                              : std::nullopt,
        reinterpret_cast<std::uintptr_t>(Stream));
  }

  PageManager<VendorTypes> &getOrCreatePageManager() {
    if (PM)
      return *PM;

    // NOTE: We need this arch cause internally we initialize the device.
    // FIXME: We need to have a DeviceTrait function to initialize the GPU
    // and call it separately here. Let's do this on a separate PR.
    auto arch = MnemeDeviceRT::GetDeviceArch();
    LOG_DEBUG("Initializing system {}", arch);
    if (DeviceID == -1)
      Runtime.origGetDeviceID(&DeviceID);
    PM = std::make_unique<PageManager<VendorTypes>>();
    DeviceChunks =
        std::make_unique<DeviceChunkSource<VendorTypes>>(*PM, DeviceID);
    DevicePacker = std::make_unique<ChunkAllocator>(*DeviceChunks,
                                                    Config::get().ChunkSize);
    if (MnemeDeviceRT::PlacesManagedMemory) {
      ReservedChunks = std::make_unique<ReservedChunkSource<VendorTypes>>(*PM);
      ReservedPacker = std::make_unique<ChunkAllocator>(
          *ReservedChunks, Config::get().ChunkSize);
    }
    return *PM;
  }

  // Captures the memory at Ptr from now on. Managed is the runtime's mapping
  // when Ptr is a managed allocation.
  void addBlob(void *Ptr, uint64_t ActualSize, uint64_t Size,
               std::optional<ManagedMapping> Managed = std::nullopt) {
    MnemeMemoryBlob<VendorTypes> Blob(ActualSize, nullptr, Size);
    Blob.mapInto(Ptr);
    AllocatedBlobs.insert({Ptr, std::move(Blob)});
    if (Managed)
      ManagedBlobs.insert({Ptr, *Managed});
  }

  // Releases the blob at Ptr and stops capturing its memory.
  DeviceError_t dropBlob(void *Ptr) {
    auto It = AllocatedBlobs.find(Ptr);
    for (const auto &View : It->second.getNamedViews())
      NamedAllocations.erase(View.Name);
    auto ret = It->second.release();
    AllocatedBlobs.erase(It);
    ManagedBlobs.erase(Ptr);
    return ret;
  }

  struct OwningBlob {
    typename BlobsByAddress<VendorTypes>::iterator It;
    uint64_t Offset;
  };

  // The blob that holds the byte at ptr, and ptr's offset in it.
  std::optional<OwningBlob> findOwningBlob(const void *ptr) {
    auto It = AllocatedBlobs.upper_bound(const_cast<void *>(ptr));
    if (It == AllocatedBlobs.begin())
      return std::nullopt;

    --It;
    uint64_t Offset = reinterpret_cast<std::uintptr_t>(ptr) -
                      reinterpret_cast<std::uintptr_t>(It->first);
    if (Offset >= It->second.getSize())
      return std::nullopt;
    return OwningBlob{It, Offset};
  }

  void registerView(OwningBlob Owner, size_t Bytes, BuiltinDType DType,
                    std::string Name) {
    auto Width = builtinByteWidth(DType);
    if (!Width || Bytes % Width)
      LOG_FATAL("named array '{}' does not contain a whole number of elements",
                Name);
    const uint64_t Count = Bytes / Width;
    registerView(Owner, {&Count, 1}, DType, std::move(Name));
  }

  void registerView(OwningBlob Owner, Span<const uint64_t> Shape,
                    BuiltinDType DType, std::string Name) {
    auto &[BasePtr, Blob] = *Owner.It;
    auto [It, Inserted] = NamedAllocations.emplace(Name, BasePtr);
    if (!Inserted && It->second != BasePtr)
      LOG_FATAL("named array '{}' already belongs to another allocation", Name);
    NamedView View{
        Name, Owner.Offset, DType, {Shape.data(), Shape.data() + Shape.size()}};
    switch (Blob.addNamedView(std::move(View))) {
    case NamedViewStatus::Ok:
      return;
    case NamedViewStatus::Invalid:
      LOG_FATAL("invalid named array '{}' offset={} allocation_size={}", Name,
                Owner.Offset, Blob.getSize());
    case NamedViewStatus::DuplicateName:
      LOG_FATAL("named array '{}' already describes a different view", Name);
    case NamedViewStatus::Overlap:
      LOG_FATAL("named array '{}' overlaps another named array", Name);
    }
  }

  // The caller must first wait for work that may still use the memory.
  DeviceError_t releaseBlob(void *ptr) {
    const auto &Blob = AllocatedBlobs.find(ptr)->second;
    uint64_t ActualSize = Blob.getActualSize();
    LOG_DEBUG("Intercepted device Free PTR:{} SIZE:{} ACTUALSIZE:{}", ptr,
              Blob.getSize(), ActualSize);
    auto ret = dropBlob(ptr);
    DevicePacker->release(ptr, ActualSize);
    return ret;
  }

  void registerExitDrain() {
    if (TimedBackend)
      return;
    TimedBackend = this;
    std::atexit([] {
      if (TimedBackend)
        TimedBackend->drainTimer();
    });
  }

  // Launches after the drain are still counted but no longer timed.
  void drainTimer() {
    if (!Timer)
      return;
    Timer->drain(DB);
    Timer.reset();
  }

  DeviceError_t launchKernel(const void *func, dim3 &GridDim, dim3 &BlockDim,
                             void **Args, size_t SharedMem,
                             DeviceStream_t Stream) {
    return Runtime.origLaunchKernel(func, GridDim, BlockDim, Args, SharedMem,
                                    Stream);
  }

  // Requires Timer; Launch names the record the duration is added to.
  DeviceError_t timeLaunchKernel(const void *func, dim3 &GridDim,
                                 dim3 &BlockDim, void **Args, size_t SharedMem,
                                 DeviceStream_t Stream,
                                 const LaunchHandle &Launch) {
    registerExitDrain();
    Timer->collect(DB);
    std::optional<StartedTiming> Started = Timer->begin(Launch, Stream);
    auto ret = launchKernel(func, GridDim, BlockDim, Args, SharedMem, Stream);
    if (Started)
      Timer->end(*Started, ret);
    return ret;
  }

  // Makes a managed allocation of size bytes at *ptr with the runtime's own
  // managed malloc, with its mapping placed where replay can map it again, and
  // captures it.
  DeviceError_t captureManagedAlloc(void **ptr, size_t size,
                                    unsigned int flags) {
    const char *api = MnemeDeviceRT::getManagedMallocFnName();
    getOrCreatePageManager();
    DeviceError_t ret;
    ManagedMapping Placed;
    {
      PlaceManagedMmap Placement(*ReservedPacker, size);
      ret = Runtime.origMallocManaged(ptr, size, flags);
      Placed = Placement.placed();
    }
    if (ret != MnemeDeviceRT::DeviceSuccess)
      return ret;
    if (!Placed.contains(*ptr, size))
      LOG_FATAL("{} returned PTR:{} SIZE:{} outside the mapping Mneme placed "
                "at {} SIZE:{}; this runtime does not map the allocation with "
                "its own anonymous mmap, so Mneme cannot record it",
                api, *ptr, size, reinterpret_cast<void *>(Placed.Start),
                Placed.Size);

    addBlob(*ptr, DevicePacker->actualSize(size), size, Placed);
    LOG_DEBUG("Intercepted {} PTR:{} SIZE:{} MAPPING:{} MAPPINGSIZE:{}", api,
              *ptr, size, reinterpret_cast<void *>(Placed.Start), Placed.Size);
    return ret;
  }

  // Frees a captured managed allocation with Free, the runtime's own free
  // named api, which must unmap its mapping before returning so that Mneme can
  // keep the addresses reserved and reuse them.
  template <typename FreeFn>
  DeviceError_t releaseManagedBlob(void *ptr, const char *api, FreeFn Free) {
    ManagedMapping Mapping = ManagedBlobs.lookup(ptr);
    DeviceError_t ret;
    bool WasUnmapped;
    {
      ReserveOnManagedMunmap Reserve(Mapping);
      ret = Free();
      WasUnmapped = Reserve.wasUnmapped();
    }
    if (ret != MnemeDeviceRT::DeviceSuccess) {
      if (WasUnmapped)
        LOG_FATAL("{} failed after unmapping PTR:{} MAPPING:{} SIZE:{}, so "
                  "Mneme can no longer record it",
                  api, ptr, reinterpret_cast<void *>(Mapping.Start),
                  Mapping.Size);
      return ret;
    }
    if (!WasUnmapped)
      LOG_FATAL("{} did not unmap the mapping at {} SIZE:{} of PTR:{} before "
                "returning, so Mneme cannot keep its addresses reserved and "
                "cannot record managed memory with this runtime",
                api, reinterpret_cast<void *>(Mapping.Start), Mapping.Size,
                ptr);
    LOG_DEBUG("Forwarded free of captured managed allocation PTR:{}", ptr);
    dropBlob(ptr);
    ReservedPacker->release(reinterpret_cast<void *>(Mapping.Start),
                            ReservedPacker->actualSize(Mapping.Size));
    return ret;
  }

public:
  RecordingBackend()
      : Timer(createLaunchTimer<VendorTypes>(Config::get().KernelTiming)),
        DB(Config::get().getDataDirectory(), Config::get().EpilogueType,
           Config::get().CopySource, Config::get().KernelTiming) {}

  void unnameView(const std::string &Name) override {
    auto It = NamedAllocations.find(Name);
    if (It == NamedAllocations.end())
      return;

    AllocatedBlobs.at(It->second).removeNamedView(Name);
    NamedAllocations.erase(It);
  }

  void nameView(const void *Ptr, Span<const std::uint64_t> Shape,
                BuiltinDType DType, std::string Name) override {
    auto Owner = findOwningBlob(Ptr);
    if (!Owner)
      LOG_FATAL("named array '{}' ptr={} is not inside a recorded allocation",
                Name, Ptr);
    if (Shape.size())
      return registerView(*Owner, Shape, DType, std::move(Name));
    if (Owner->Offset)
      LOG_FATAL("named array '{}' ptr={} is not the start of a recorded "
                "allocation; use mneme::Span for a region",
                Name, Ptr);
    registerView(*Owner, Owner->It->second.getSize(), DType, std::move(Name));
  }

  void setMetadataForName(const std::string &Name, Metadata Md) override {
    auto It = NamedAllocations.find(Name);
    if (It == NamedAllocations.end())
      throw std::invalid_argument("Unknown named array '" + Name + "'");

    auto &Blob = AllocatedBlobs.at(It->second);
    auto Status = Blob.setNamedAnnotation(Name, std::move(Md));
    if (Status != AnnotationStatus::Ok)
      LOG_FATAL("Cannot annotate named array '{}': {}", Name,
                describeAnnotationStatus(Status));
  }

  bool setMetadataForPointer(const void *ptr, Metadata md) override {
    auto It = AllocatedBlobs.find(const_cast<void *>(ptr));
    if (It == AllocatedBlobs.end())
      LOG_FATAL("annotation ptr={} tag={} is not the start of a recorded "
                "allocation; annotate a pointer inside one with its size in "
                "bytes",
                ptr, md.tag.value_or("no_tag"));

    auto &Blob = It->second;
    auto Name = std::exchange(md.tag, std::nullopt);
    auto Status = Blob.setAnnotation({0, Blob.getSize()}, md);
    if (Status != AnnotationStatus::Ok)
      LOG_FATAL("annotation {} ptr={} size={} builtin={} tag={}",
                describeAnnotationStatus(Status), ptr, Blob.getSize(),
                static_cast<unsigned>(md.builtin), Name.value_or("no_tag"));
    if (Name)
      registerView({It, 0}, Blob.getSize(), md.builtin, std::move(*Name));
    return true;
  }

  bool setMetadataForRegion(const void *ptr, size_t bytes,
                            Metadata md) override {
    auto Owner = findOwningBlob(ptr);
    if (!Owner)
      LOG_FATAL("region annotation ptr={} bytes={} tag={} is not inside a "
                "recorded allocation",
                ptr, bytes, md.tag.value_or("no_tag"));

    auto &[BasePtr, Blob] = *Owner->It;
    auto Name = std::exchange(md.tag, std::nullopt);
    auto Status = Blob.setAnnotation({Owner->Offset, bytes}, md);
    if (Status != AnnotationStatus::Ok)
      LOG_FATAL("region annotation {} ptr={} base_ptr={} offset={} bytes={} "
                "blob_size={} builtin={} elem_size={} tag={}",
                describeAnnotationStatus(Status), ptr, BasePtr, Owner->Offset,
                bytes, Blob.getSize(), static_cast<unsigned>(md.builtin),
                builtinByteWidth(md.builtin), Name.value_or("no_tag"));
    if (Name)
      registerView(*Owner, bytes, md.builtin, std::move(*Name));
    return true;
  }

  bool getMetadataForPointer(const void *ptr, Metadata &md) const override {
    if (!ptr)
      return false;

    auto It = AllocatedBlobs.find(const_cast<void *>(ptr));
    if (It == AllocatedBlobs.end())
      return false;

    md = It->second.annotationAt(0).MD;
    return true;
  }

  bool eraseMetadataForPointer(const void *ptr) override {
    if (!ptr)
      return false;

    auto It = AllocatedBlobs.find(const_cast<void *>(ptr));
    if (It == AllocatedBlobs.end())
      return false;

    It->second.resetAnnotations();
    return true;
  }

  DeviceError_t rtMalloc(void **ptr, size_t size) override {
    // The runtime still initializes the device for an empty allocation.
    if (size == 0) {
      auto ret = Runtime.origMallocDevice(ptr, 0);
      if (ret == MnemeDeviceRT::DeviceSuccess)
        trackPassthroughAlloc(*ptr, 0, MnemeDeviceRT::getDeviceMallocFnName());
      return ret;
    }

    getOrCreatePageManager();

    uint64_t ActualSize = DevicePacker->actualSize(size);
    if (!DevicePacker->packs(ActualSize) && !WarnedUnpacked) {
      LOG_WARN("Mapping {}-byte allocation separately; raise "
               "MNEME_CHUNK_SIZE to pack it",
               size);
      WarnedUnpacked = true;
    }
    *ptr = DevicePacker->allocate(ActualSize);
    if (!*ptr)
      return MnemeDeviceRT::DeviceOutOfMemory;
    addBlob(*ptr, ActualSize, size);
    LOG_DEBUG("Intercepted Device Malloc PTR:{} SIZE:{} ACTUALSIZE:{}", *ptr,
              size, ActualSize);
    return MnemeDeviceRT::DeviceSuccess;
  }

  DeviceError_t rtManagedMalloc(void **ptr, size_t size,
                                unsigned int flags) override {
    if (MnemeDeviceRT::PlacesManagedMemory && size != 0)
      return captureManagedAlloc(ptr, size, flags);

    auto ret = Runtime.origMallocManaged(ptr, size, flags);
    if (ret == MnemeDeviceRT::DeviceSuccess)
      trackPassthroughAlloc(*ptr, size,
                            MnemeDeviceRT::getManagedMallocFnName());
    return ret;
  }

  DeviceError_t rtHostMalloc(void **ptr, size_t size,
                             unsigned int flags) override {
    auto ret = Runtime.origMallocPinned(ptr, size, flags);
    if (ret == MnemeDeviceRT::DeviceSuccess)
      trackPassthroughAlloc(*ptr, size, MnemeDeviceRT::getPinnedMallocFnName());
    return ret;
  }

  void trackPassthroughAlloc(void *ptr, size_t size, const char *api) override {
    if (!ptr)
      return;
    PassthroughAllocs.insert(ptr);
    LOG_DEBUG("Intercepted {} PTR:{} SIZE:{}; will not be able to replay "
              "Kernels accessing it",
              api, ptr, size);
  }

  DeviceError_t rtFree(void *ptr) override {
    if (ptr == nullptr) {
      LOG_WARN("Mneme was instructed to de-allocate nullptr..., skipping");
      return MnemeDeviceRT::DeviceSuccess;
    }
    if (ManagedBlobs.contains(ptr))
      return releaseManagedBlob(ptr, MnemeDeviceRT::getDeviceFreeFnName(),
                                [&] { return Runtime.origFreeDevice(ptr); });
    if (!AllocatedBlobs.count(ptr)) {
      if (PassthroughAllocs.erase(ptr)) {
        LOG_DEBUG("Forwarding free of vendor runtime allocation PTR:{}", ptr);
        return Runtime.origFreeDevice(ptr);
      }
      LOG_CRITICAL("Free address that is not being allocated through Mneme {}",
                   ptr);
      LOG_FATAL("Free address that is not being allocated through Mneme\n");
    }
    // Like hipFree, wait for kernels that may still use the memory, and report
    // their errors.
    auto ret = MnemeDeviceRT::DeviceSynchronize();
    if (ret != MnemeDeviceRT::DeviceSuccess) {
      LOG_WARN("Not freeing PTR:{}: device synchronize failed", ptr);
      return ret;
    }
    return releaseBlob(ptr);
  }

  DeviceError_t rtFreeAsync(void *ptr, DeviceStream_t stream) override {
    if (ManagedBlobs.contains(ptr))
      return releaseManagedBlob(ptr, MnemeDeviceRT::getAsyncFreeFnName(), [&] {
        return Runtime.origFreeAsync(ptr, stream);
      });
    if (AllocatedBlobs.count(ptr)) {
      // Mneme releases its memory right away, so first wait for the work
      // queued on the stream that may still use it. The sync fails during
      // stream capture; keep the memory then.
      auto ret = MnemeDeviceRT::DeviceStreamSynchronize(stream);
      if (ret != MnemeDeviceRT::DeviceSuccess) {
        LOG_WARN("Not freeing PTR:{}: stream synchronize failed", ptr);
        return ret;
      }
      return releaseBlob(ptr);
    }
    if (ptr == nullptr || PassthroughAllocs.erase(ptr))
      LOG_DEBUG("Forwarding async free of vendor runtime allocation PTR:{}",
                ptr);
    else
      // Allocated by a function Mneme does not hook; let the runtime decide.
      LOG_WARN("Forwarding async free of unknown address PTR:{}", ptr);
    return Runtime.origFreeAsync(ptr, stream);
  }

  DeviceError_t rtHostFree(void *ptr) override {
    if (ManagedBlobs.contains(ptr))
      return releaseManagedBlob(ptr, MnemeDeviceRT::getPinnedFreeFnName(),
                                [&] { return Runtime.origFreeHost(ptr); });
    PassthroughAllocs.erase(ptr);
    auto ret = Runtime.origFreeHost(ptr);
    LOG_DEBUG("Free pinned address:{}", ptr);
    return ret;
  }

  DeviceError_t rtLaunchKernel(const void *func, dim3 &GridDim, dim3 &BlockDim,
                               void **Args, size_t SharedMem,
                               DeviceStream_t Stream) override {
    const auto Occurrence = observeLaunch(Stream);
    getOrCreatePageManager();

    auto Launch =
        DB.registerLaunch(func, GridDim, BlockDim, SharedMem, Occurrence);
    if (!Launch) {
      LOG_DEBUG("Kernel {} has no record", func);
      return launchKernel(func, GridDim, BlockDim, Args, SharedMem, Stream);
    }
    const std::string &KernelName = DB.kernelName(Launch->StaticHash);

    bool InRecordingScope =
        Config::get().RecordingFilterMode != FilterMode::Scoped ||
        detail::scopeAllowsRecording(func);
    auto CaptureEpilogue =
        InRecordingScope ? DB.takeSnapshot<VendorTypes>(
                               func, *Launch, AllocatedBlobs, Args, Stream)
                         : std::nullopt;
    if (CaptureEpilogue)
      LOG_INFO("Successfully Recorded Prologue of Kernel {} NAME:{} GRID:({}, "
               "{}, {}) "
               "BLOCK:({}, {}, "
               "{}) SHM_SIZE:{}",
               func, KernelName, GridDim.x, GridDim.y, GridDim.z, BlockDim.x,
               BlockDim.y, BlockDim.z, SharedMem);
    auto ret =
        Timer ? timeLaunchKernel(func, GridDim, BlockDim, Args, SharedMem,
                                 Stream, *Launch)
              : launchKernel(func, GridDim, BlockDim, Args, SharedMem, Stream);
    if (CaptureEpilogue) {
      (*CaptureEpilogue)();
      LOG_INFO("Successfully Recorded Epilogue of Kernel {} NAME:{} GRID:({}, "
               "{}, {}) "
               "BLOCK:({}, {}, "
               "{}) SHM_SIZE:{}",
               func, KernelName, GridDim.x, GridDim.y, GridDim.z, BlockDim.x,
               BlockDim.y, BlockDim.z, SharedMem);
      // write kernel record incrementally after epilogue is recorded
      DB.writeKernelJSON(Launch->StaticHash);
    }
    return ret;
  }

  DeviceError_t rtSetDevice(int deviceID) override {
    auto ret = Runtime.origSetDeviceID(deviceID);
    if (DeviceID == -1) {
      DeviceID = deviceID;
    } else if (PM == nullptr) {
      DeviceID = deviceID;
    } else if (deviceID == DeviceID) {
      // no change; ignore
    } else if (DeviceID != -1 && PM != nullptr) {
      LOG_CRITICAL("Setting Device ID although it already "
                   "set and memory is "
                   "allocated");
    }
    return ret;
  }

  DeviceError_t rtGetDevice(int *deviceID) override {
    return Runtime.origGetDeviceID(deviceID);
  }

  ~RecordingBackend() {
    if (TimedBackend == this)
      TimedBackend = nullptr;
    DB.flush();

    LOG_DEBUG("RecordingBackend destructor: releasing {} blobs",
              AllocatedBlobs.size());

    // Release all unreleased blobs before the map destructs
    for (auto &Entry : AllocatedBlobs) {
      auto &Blob = Entry.second;
      if (Blob.getBlobAddr() != nullptr) {
        LOG_DEBUG("Releasing blob at addr={} during recorder cleanup",
                  Blob.getBlobAddr());
        Blob.release();
      }
    }

    DevicePacker.reset();
    DeviceChunks.reset();
    // The runtime still owns these allocations and may touch or unmap them
    // after Mneme is gone, so their reserved chunks must stay mapped.
    if (!ManagedBlobs.empty()) {
      (void)ReservedPacker.release();
      (void)ReservedChunks.release();
    }
    ReservedPacker.reset();
    ReservedChunks.reset();
    PM.reset();

    LOG_DEBUG("RecordingBackend destructor complete");
  }
};

} // namespace mneme
