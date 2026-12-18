#include "MnemeAnnotationRuntime.hpp"
#include "mneme/MnemeRuntime.hpp"
#include <stdexcept>

namespace mneme {

void annotate(const named &Target, Metadata Md) {
  if (mneme_set_metadata_for_name)
    mneme_set_metadata_for_name(Target.Name, std::move(Md));
}

void annotate(const void *ptr, Metadata md) {
  detail::annotate_impl(ptr, std::move(md));
}

void annotate(const void *ptr, std::size_t bytes, Metadata md) {
  detail::annotate_region_impl(ptr, bytes, std::move(md));
}

void unname(const std::string &Name) {
  if (mneme_unname_view)
    mneme_unname_view(Name);
}

namespace detail {

void name_impl(const void *Ptr, Span<const std::uint64_t> Shape,
               BuiltinDType DType, std::string Name) {
  if (mneme_name_view)
    mneme_name_view(Ptr, Shape, DType, std::move(Name));
}

std::size_t checked_bytes(std::size_t Count, std::size_t Width) {
  if (Count > SIZE_MAX / Width)
    throw std::overflow_error("mneme::Span byte size overflows size_t");
  return Count * Width;
}

bool check_mdspan(MDSpanStatus Status) {
  if (Status == MDSpanStatus::Valid)
    return true;
  if (!recording_enabled())
    return false;
  if (Status == MDSpanStatus::Empty)
    throw std::invalid_argument("mneme::MDSpan dimensions cannot be zero");
  if (Status == MDSpanStatus::NegativeExtent)
    throw std::invalid_argument("mneme::MDSpan dimensions cannot be negative");
  throw std::overflow_error("mneme::MDSpan byte size overflows size_t");
}

void unsupported_tag() {
  if (recording_enabled())
    throw std::invalid_argument(
        "mneme::annotate: a tagged pointer requires a BuiltinDType mapping");
}

void annotate_impl(const void *ptr, Metadata md) {
  if (mneme_set_metadata_for_ptr)
    mneme_set_metadata_for_ptr(ptr, std::move(md));
}

void annotate_region_impl(const void *ptr, std::size_t bytes, Metadata md) {
  if (mneme_set_metadata_for_region)
    mneme_set_metadata_for_region(ptr, bytes, std::move(md));
}

bool get_annotation(const void *ptr, Metadata &md) {
  if (!mneme_get_metadata_for_ptr)
    return false;

  return mneme_get_metadata_for_ptr(ptr, &md);
}

void erase_annotation(const void *ptr) {
  if (mneme_erase_metadata_for_ptr)
    mneme_erase_metadata_for_ptr(ptr);
}

} // namespace detail
} // namespace mneme
