// clang-format off
// RUN: rm -rf "%t.$$.mneme" && mkdir -p "%t.$$.mneme"
// RUN: LD_PRELOAD=MNEME_PRELOAD_LIB MNEME_LOG_LEVEL=debug MNEME_DATA_DIR="%t.$$.mneme" %build/test_annotation%ext | %FILECHECK %s --check-prefixes=CHECK
// RUN: %RR "%t.$$.mneme" | %FILECHECK %s --check-prefix=CHECK-RR
// RUN: rm -rf "%t.$$.mneme"
// clang-format on

#include <array>
#include <iostream>
#include <type_traits>
#include <utility>
#include <vector>

#include "mneme/DeviceTraits.hpp"
#include "mneme/MnemeAnnotation.hpp"

using namespace mneme;

static_assert(
    std::is_same_v<decltype(Span(std::declval<float *>(), 4)), Span<float>>);
static_assert(std::is_same_v<decltype(Span(std::declval<const double *>(), 4)),
                             Span<const double>>);
static_assert(
    std::is_same_v<decltype(Span(std::declval<std::vector<double> &>())),
                   Span<double>>);
static_assert(std::is_convertible_v<Span<float>, Span<const float>>);
static_assert(!std::is_convertible_v<Span<const float>, Span<float>>);

constexpr float HostArray[6] = {};
static_assert(std::is_same_v<decltype(Span(HostArray)), Span<const float>>);
static_assert(Span(HostArray).size_bytes() == 6 * sizeof(float));
static_assert(Span(HostArray).subspan(2, 3).data() == HostArray + 2);
static_assert(Span(HostArray).subspan(2, 3).size_bytes() == 3 * sizeof(float));

constexpr std::array<std::int32_t, 5> HostStdArray = {};
static_assert(Span(HostStdArray).size_bytes() == 5 * sizeof(std::int32_t));

#ifdef MNEME_ENABLE_HIP
using MnemeDeviceRT = DeviceTraits<DeviceVendors::HIP>;
#elif defined(MNEME_ENABLE_CUDA)
using MnemeDeviceRT = DeviceTraits<DeviceVendors::CUDA>;
#endif

// A simple kernel that takes a float pointer argument so the preload captures
// at least one annotated blob in the prologue/epilogue snapshots.
__global__ void annotation_kernel(float *data, int n) {
  int idx = threadIdx.x + blockIdx.x * blockDim.x;
  if (idx < n)
    data[idx] = static_cast<float>(idx);
}

int main() {
  const int N = 64;
  const int AliasOffset = 16;
  const int AliasLen = 24;

  float *d_ptr = nullptr;
  MnemeDeviceRT::DeviceMalloc(reinterpret_cast<void **>(&d_ptr),
                              N * sizeof(float));
  float *d_alias = d_ptr + AliasOffset;

  // Annotate the device pointer before the kernel launch so the preload can
  // attach metadata to the recorded snapshot.
  mneme::annotate(d_ptr, mneme::Metadata{
                             .builtin = mneme::BuiltinDType::F32,
                             .threshold = 0.001,
                             .threshold_kind = mneme::ThresholdKind::Relative,
                             .norm = mneme::Norm::Linf,
                             .tag = std::string("test_ptr"),
                         });

  mneme::annotate(mneme::Span(d_alias, AliasLen),
                  mneme::Metadata{
                      .threshold = 0.002,
                      .threshold_kind = mneme::ThresholdKind::Relative,
                      .norm = mneme::Norm::L2,
                  });

  float *workspace = nullptr;
  if (MnemeDeviceRT::DeviceErrorCheck(MnemeDeviceRT::DeviceMalloc(
          reinterpret_cast<void **>(&workspace), N * sizeof(float))))
    return -1;
  mneme::name(workspace, "scratch");
  if (MnemeDeviceRT::DeviceErrorCheck(MnemeDeviceRT::DeviceFree(workspace)))
    return -1;
  if (MnemeDeviceRT::DeviceErrorCheck(MnemeDeviceRT::DeviceMalloc(
          reinterpret_cast<void **>(&workspace), N * sizeof(float))))
    return -1;
  mneme::name(mneme::Span(workspace, N / 2), "scratch");
  mneme::name(mneme::MDSpan(workspace + N / 2, 2, 4, 4), "pressure");

  mneme::unname("test_ptr");
  mneme::unname("test_ptr");
  mneme::unname("scratch");
  mneme::annotate(mneme::MDSpan(workspace, 3, 8),
                  {.threshold = 0.25, .tag = "test_ptr"});
  mneme::name(mneme::Span(workspace + 24, 8), "density");
  mneme::name(d_ptr, "scratch");

  mneme::annotate(mneme::named("pressure"), {.threshold = 0.125});

  annotation_kernel<<<1, AliasLen>>>(d_alias, AliasLen);

  auto EC = MnemeDeviceRT::DeviceErrorCheck(MnemeDeviceRT::DeviceSynchronize());
  if (MnemeDeviceRT::DeviceErrorCheck(MnemeDeviceRT::DeviceFree(workspace)))
    return -1;
  if (EC) {
    std::cout << "Device error: " << EC.value() << "\n";
    MnemeDeviceRT::DeviceFree(d_ptr);
    return -1;
  }

  std::cout << "OK\n";
  MnemeDeviceRT::DeviceFree(d_ptr);
  return 0;
}

// clang-format off
// CHECK: OK
// CHECK-RR: DemangledName: annotation_kernel(float*, int)
// CHECK-RR: NumModules: 1
// CHECK-RR: NumInstances: 1
// CHECK-RR-DAG: {{^}}Annotation: offset=0 extent=64 threshold=0.001 threshold_kind=1 builtin=9 norm=3{{$}}
// CHECK-RR-DAG: {{^}}Annotation: offset=64 extent=96 threshold=0.002 threshold_kind=1 builtin=9 norm=2{{$}}
// CHECK-RR-DAG: {{^}}Annotation: offset=160 extent=96 threshold=0.001 threshold_kind=1 builtin=9 norm=3{{$}}
// CHECK-RR-DAG: {{^}}Annotation: offset=0 extent=96 threshold=0.25 threshold_kind=0 builtin=9 norm=0{{$}}
// CHECK-RR-DAG: {{^}}Annotation: offset=128 extent=128 threshold=0.125 threshold_kind=0 builtin=9 norm=0{{$}}
// CHECK-RR-DAG: NamedView: scratch offset=0 builtin=9 shape=[64]
// CHECK-RR-DAG: NamedView: test_ptr offset=0 builtin=9 shape=[3, 8]
// CHECK-RR-DAG: NamedView: density offset=96 builtin=9 shape=[8]
// CHECK-RR-DAG: NamedView: pressure offset=128 builtin=9 shape=[2, 4, 4]
// clang-format on
