#include "mneme/MnemeSnapshotFormat.hpp"
#include <fstream>
#include <iostream>

using namespace mneme;

#ifdef MNEME_ENABLE_HIP
constexpr auto Vendor = DeviceVendors::HIP;
#elif defined(MNEME_ENABLE_CUDA)
constexpr auto Vendor = DeviceVendors::CUDA;
#endif

bool checkMDSpan() {
  static constexpr double Data[25] = {};
  constexpr MDSpan Region(Data + 1, 2, 3u, std::size_t{4});
  static_assert(Region.data() == Data + 1);
  static_assert(Region.size() == 24 &&
                Region.size_bytes() == 24 * sizeof(double));
  static_assert(Region.shape()[0] == 2 && Region.shape()[1] == 3 &&
                Region.shape()[2] == 4);

  for (int Dim : {0, -1}) {
    try {
      MDSpan Invalid(Data, 1, Dim);
      return false;
    } catch (const std::invalid_argument &) {
    }
  }

  try {
    MDSpan TooLarge(Data, SIZE_MAX / sizeof(double), 2);
    return false;
  } catch (const std::overflow_error &) {
  }
  return true;
}

bool checkNamedViews() {
  using Status = NamedViewStatus;
  MnemeMemoryBlob<Vendor> Blob(128, nullptr, 128);
  const NamedView First{"density", 0, BuiltinDType::F64, {8}};
  const NamedView Second{"pressure", 64, BuiltinDType::F32, {4, 4}};
  const std::vector<NamedView> Expected{First, Second};
  if (Blob.addNamedView(First) != Status::Ok ||
      Blob.addNamedView(Second) != Status::Ok ||
      Blob.addNamedView(First) != Status::Ok ||
      Blob.getNamedViews() != Expected) {
    std::cerr << "Failed to register adjacent views or repeat a name\n";
    return false;
  }
  if (Blob.addNamedView({"density", 0, BuiltinDType::F64, {2, 4}}) !=
          Status::DuplicateName ||
      Blob.addNamedView({"density", 0, BuiltinDType::I64, {8}}) !=
          Status::DuplicateName ||
      Blob.addNamedView({"workspace", 0, BuiltinDType::U8, {128}}) !=
          Status::Overlap ||
      Blob.addNamedView({"alias", 60, BuiltinDType::F32, {2}}) !=
          Status::Overlap) {
    std::cerr << "Failed to reject a conflicting named view\n";
    return false;
  }

  const std::vector<NamedView> Invalid{
      {"", 0, BuiltinDType::U8, {1}},
      {"empty", 0, BuiltinDType::U8, {}},
      {"zero", 0, BuiltinDType::U8, {2, 0}},
      {"overflow", 0, BuiltinDType::F64, {2, UINT64_MAX}},
      {"offset", UINT64_MAX, BuiltinDType::U8, {1}},
      {"unaligned", 2, BuiltinDType::F32, {1}},
      {"past_end", 64, BuiltinDType::F64, {9}},
      {"past_end_2d", 64, BuiltinDType::F64, {3, 3}},
      {"unknown", 0, static_cast<BuiltinDType>(255), {1}}};
  for (const auto &View : Invalid) {
    if (Blob.addNamedView(View) != Status::Invalid ||
        Blob.replaceNamedViews({View}) || Blob.getNamedViews() != Expected) {
      std::cerr << "Invalid named view changed blob: " << View.Name << "\n";
      return false;
    }
  }
  Metadata Md;
  Md.threshold = 0.25;
  if (Blob.verificationName(Blob.annotationAt(0)) != "no_tag" ||
      Blob.setAnnotation({0, 64}, Md) != AnnotationStatus::Ok ||
      Blob.verificationName(Blob.annotationAt(0)) != First.Name)
    return false;
  Metadata Pressure;
  Pressure.threshold = 0.125;
  Pressure.tag = Second.Name;
  if (Blob.setNamedAnnotation(Second.Name, Pressure) != AnnotationStatus::Ok)
    return false;
  const auto &Region = Blob.annotationAt(64);
  if (Region.Range != ByteSpan{64, 64} || Region.MD.tag ||
      Region.MD.builtin != Second.DType ||
      Region.MD.threshold != Pressure.threshold ||
      Blob.annotationAt(0).MD.threshold != Md.threshold ||
      Blob.getNamedViews() != Expected)
    return false;

  Pressure.tag = First.Name;
  try {
    Blob.setNamedAnnotation(Second.Name, Pressure);
    std::cerr << "Accepted a conflicting tag on a named view\n";
    return false;
  } catch (const std::invalid_argument &) {
  }

  Blob.removeNamedView(First.Name);
  Blob.removeNamedView(First.Name);
  if (Blob.getNamedViews() != std::vector<NamedView>{Second} ||
      Blob.annotationAt(0).MD.threshold != Md.threshold ||
      Blob.verificationName(Blob.annotationAt(0)) != "no_tag" ||
      Blob.addNamedView(First) != Status::Ok) {
    std::cerr << "Removing a name changed its annotation or a neighboring view\n";
    return false;
  }
  if (!Blob.replaceNamedViews(Expected))
    return false;
  if (Blob.setAnnotation({16, 32}, {}) != AnnotationStatus::Ok ||
      Blob.getNamedViews() != Expected || !Blob.replaceNamedViews({Second}) ||
      Blob.getNamedViews() != std::vector<NamedView>{Second}) {
    std::cerr << "Unexpected named views after annotation or replacement\n";
    return false;
  }
  return true;
}

bool checkSnapshots(bool Legacy) {
  void *Addr = reinterpret_cast<void *>(0x1000);
  Metadata Md;
  if (Legacy)
    Md.tag = "field";
  const std::vector<MemoryAnnotation> Regions{
      {{0, 4}, Md}, {{4, 4}, {}}, {{8, 8}, Md}};
  const std::vector<NamedView> Before{{"field", 0, BuiltinDType::F32, {4}}};
  const std::vector<NamedView> After{{"x", 0, BuiltinDType::F32, {2}},
                                     {"y", 8, BuiltinDType::U8, {2, 2, 2}}};

  auto Write = [&](const std::string &Path, SnapshotHeader Header,
                   const std::vector<NamedView> &Views) {
    std::string Bytes;
    llvm::raw_string_ostream OS(Bytes);
    Header.write(OS);
    util::writeScalar(OS, size_t{0});
    util::writeScalar(OS, size_t{1});
    BlobHeader{16, 16, Addr}.write(OS);
    if (Header.Kind == SnapshotKind::Bytes)
      util::writeBytes(OS, llvm::StringRef("0123456789abcdef"));
    writeAnnotationsToStream(OS, Regions);
    if (!Legacy)
      snapshot_detail::writeNamedViews(OS, Views);
    if (Header.Kind == SnapshotKind::Bytes) {
      util::writeScalar(OS, size_t{0});
    } else {
      util::writeScalar(OS, size_t{1});
      util::writeScalar(OS, size_t{4});
      util::writeScalar(OS, size_t{2});
      util::writeBytes(OS, llvm::StringRef("XY"));
    }
    std::ofstream(Path, std::ios::binary).write(Bytes.data(), Bytes.size());
  };

  using namespace snapshot_layout;
  using Registry = SnapshotFormatRegistry<Vendor>;
  const std::string Base = "named-views.base.mneme";
  const std::string Diff = "named-views.diff.mneme";
  Write(Base, Legacy ? BytesV1 : BytesV2, Before);
  Write(Diff, Legacy ? DiffV2 : DiffV3, After);
  auto Full =
      Registry::open(Base)->read("kernel", BaseSnapshotSource<Vendor>());
  auto Patched =
      Registry::open(Diff)->read("kernel", BaseSnapshotSource<Vendor>(Base));
  const auto &A = Full.DeviceMemory.at(Addr);
  const auto &B = Patched.DeviceMemory.at(Addr);
  if (A.getAnnotations() != Regions || B.getAnnotations() != Regions ||
      std::memcmp(A.getHostData(), "0123456789abcdef", 16) ||
      std::memcmp(B.getHostData(), "0123XY6789abcdef", 16))
    return false;
  if (A.verificationName(A.annotationAt(0)) != "field")
    return false;
  if (Legacy)
    return A.getNamedViews().empty() && B.getNamedViews().empty();
  return A.getNamedViews() == Before && B.getNamedViews() == After &&
         A.verificationName(A.annotationAt(4)) == "field" &&
         B.verificationName(B.annotationAt(4)) == "x" &&
         B.verificationName(B.annotationAt(8)) == "y";
}

int main() {
  if (!checkMDSpan() || !checkNamedViews() || !checkSnapshots(true) ||
      !checkSnapshots(false)) {
    std::cerr << "Named view validation or snapshot decoding failed\n";
    return 1;
  }
  return 0;
}
