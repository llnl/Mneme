#include "diff_scatter.hpp"
#include <mneme/DeviceTraits.hpp>

namespace mneme::python {

// Each group copies one byte range. Multiple ranges share a block so tiny
// patches don't each consume an entire block on the device.
static constexpr unsigned Lanes = 8;
static constexpr unsigned Threads = 256;

__global__ void scatterKernel(const uint8_t *Payload, const DiffPatch *Patches,
                              uint32_t Count) {
  unsigned Index = blockIdx.x * (Threads / Lanes) + threadIdx.x / Lanes;
  if (Index >= Count)
    return;
  const auto Patch = Patches[Index];
  for (unsigned I = threadIdx.x % Lanes; I < Patch.Size; I += Lanes)
    Patch.Destination[I] = Payload[Patch.Offset + I];
}

void scatterDiff(const uint8_t *Payload, const DiffPatch *Patches,
                 uint32_t Count) {
  constexpr unsigned PerBlock = Threads / Lanes;
  scatterKernel<<<(Count + PerBlock - 1) / PerBlock, Threads>>>(Payload,
                                                                Patches, Count);
#ifdef MNEME_ENABLE_HIP
  auto Error = DeviceTraits<HIP>::DeviceErrorCheck(hipGetLastError());
#else
  auto Error = DeviceTraits<CUDA>::DeviceErrorCheck(cudaGetLastError());
#endif
  if (Error)
    LOG_FATAL("Launching snapshot diff scatter: {}", *Error);
}

} // namespace mneme::python
