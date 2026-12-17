#pragma once

#include "mneme/MnemeAnnotation.hpp"

#include <cstddef>

extern "C" {
bool mneme_recording_enabled() __attribute__((weak));
void mneme_unname_view(const std::string &Name) __attribute__((weak));
void mneme_name_view(const void *Ptr, std::optional<std::size_t> Bytes,
                     mneme::BuiltinDType DType, std::string Name)
    __attribute__((weak));
void mneme_set_metadata_for_name(const std::string &Name, mneme::Metadata Md)
    __attribute__((weak));
bool mneme_set_metadata_for_ptr(const void *ptr, mneme::Metadata md)
    __attribute__((weak));
bool mneme_set_metadata_for_region(const void *ptr, std::size_t bytes,
                                   mneme::Metadata md) __attribute__((weak));
bool mneme_get_metadata_for_ptr(const void *ptr, mneme::Metadata *md)
    __attribute__((weak));
bool mneme_erase_metadata_for_ptr(const void *ptr) __attribute__((weak));
}

namespace mneme {
namespace detail {

void annotate_impl(const void *ptr, Metadata md);
void annotate_region_impl(const void *ptr, std::size_t bytes, Metadata md);
bool get_annotation(const void *ptr, Metadata &md);
void erase_annotation(const void *ptr);

} // namespace detail
} // namespace mneme
