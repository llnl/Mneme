#pragma once
//===----------------------------------------------------------------------===//
// mneme_annotate.h - User-facing annotation API for Mneme
//
// This header declares mneme::annotate(ptr, Metadata{...}) and sub-region
// overloads such as mneme::annotate(Span(ptr, count), Metadata{...}).
// It is intentionally *interface-only*: no lambdas / comparators yet.
//
// Example:
//   double* p = ...;
//   mneme::annotate(p, mneme::Metadata{
//     .dtype = mneme::Type::Builtin,
//     .builtin = mneme::BuiltinDType::F64,
//     .threshold = 0.1,
//     .threshold_kind = mneme::ThresholdKind::Absolute,
//     .norm = mneme::Norm::Linf,
//   });
//
// You can also use the typed helper:
//   mneme::annotate<double>(p, mneme::Metadata{ .threshold = 0.1 });
//
// Or annotate a sub-region of 128 elements:
//   mneme::annotate(mneme::Span(p + 64, 128),
//                   mneme::Metadata{ .threshold = 0.1 });
//
//===----------------------------------------------------------------------===//

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace mneme {

// Built-in scalar dtypes Mneme knows about today.
enum class BuiltinDType : std::uint8_t {
  U8 = 0,
  I8,
  U16,
  I16,
  U32,
  I32,
  U64,
  I64,
  F16,
  F32,
  F64,
};

// The size in bytes of one element of builtin, or 0 if builtin is not one of
// the enumerators, as when it was read from a corrupt file.
constexpr std::size_t builtinByteWidth(BuiltinDType builtin) {
  switch (builtin) {
  case BuiltinDType::U8:
  case BuiltinDType::I8:
    return 1;
  case BuiltinDType::U16:
  case BuiltinDType::I16:
  case BuiltinDType::F16:
    return 2;
  case BuiltinDType::U32:
  case BuiltinDType::I32:
  case BuiltinDType::F32:
    return 4;
  case BuiltinDType::U64:
  case BuiltinDType::I64:
  case BuiltinDType::F64:
    return 8;
  }
  return 0;
}

// Return the scalar type name, or nullptr for an unknown value.
constexpr const char *builtinTypeName(BuiltinDType builtin) {
  switch (builtin) {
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

// How to interpret `threshold`.
enum class ThresholdKind : std::uint8_t {
  Absolute = 0,
  Relative = 1,
};

// If the pointer represents a collection, which norm to use for aggregation.
enum class Norm : std::uint8_t {
  None = 0, // interpret threshold per-element / per-scalar
  L1,
  L2,
  Linf,
};

// Core metadata attached to a pointer/region.
struct Metadata {
  // Builtin dtype (used when dtype == Builtin).
  BuiltinDType builtin = BuiltinDType::U8;

  // Error threshold semantics.
  double threshold = 0.0;
  ThresholdKind threshold_kind = ThresholdKind::Absolute;

  // Aggregation semantics (for arrays/regions). Optional.
  Norm norm = Norm::None;

  // Shorthand for calling mneme::name on the annotated pointer or span.
  std::optional<std::string> tag = std::nullopt;
};

inline bool operator==(const Metadata &LHS, const Metadata &RHS) {
  return LHS.builtin == RHS.builtin && LHS.threshold == RHS.threshold &&
         LHS.threshold_kind == RHS.threshold_kind && LHS.norm == RHS.norm &&
         LHS.tag == RHS.tag;
}

inline bool operator!=(const Metadata &LHS, const Metadata &RHS) {
  return !(LHS == RHS);
}

// --------- Builtin dtype mapping helpers (optional sugar) ------------------

namespace detail {
struct unmapped_builtin_dtype {};
} // namespace detail

template <class T> struct builtin_dtype_of : detail::unmapped_builtin_dtype {
  static constexpr BuiltinDType value = BuiltinDType::U8;
};

template <> struct builtin_dtype_of<float> {
  static constexpr BuiltinDType value = BuiltinDType::F32;
};
template <> struct builtin_dtype_of<double> {
  static constexpr BuiltinDType value = BuiltinDType::F64;
};

template <> struct builtin_dtype_of<std::int8_t> {
  static constexpr BuiltinDType value = BuiltinDType::I8;
};
template <> struct builtin_dtype_of<std::uint8_t> {
  static constexpr BuiltinDType value = BuiltinDType::U8;
};
template <> struct builtin_dtype_of<std::int16_t> {
  static constexpr BuiltinDType value = BuiltinDType::I16;
};
template <> struct builtin_dtype_of<std::uint16_t> {
  static constexpr BuiltinDType value = BuiltinDType::U16;
};
template <> struct builtin_dtype_of<std::int32_t> {
  static constexpr BuiltinDType value = BuiltinDType::I32;
};
template <> struct builtin_dtype_of<std::uint32_t> {
  static constexpr BuiltinDType value = BuiltinDType::U32;
};
template <> struct builtin_dtype_of<std::int64_t> {
  static constexpr BuiltinDType value = BuiltinDType::I64;
};
template <> struct builtin_dtype_of<std::uint64_t> {
  static constexpr BuiltinDType value = BuiltinDType::U64;
};

// Whether T has a specialization of builtin_dtype_of, rather than falling back
// to U8.
template <class T>
struct has_builtin_dtype
    : std::bool_constant<!std::is_base_of_v<detail::unmapped_builtin_dtype,
                                            builtin_dtype_of<T>>> {};

template <class T>
inline constexpr bool has_builtin_dtype_v = has_builtin_dtype<T>::value;

// A view of Count contiguous elements of type T starting at Data.
template <class T> class Span {
  template <class Container>
  using ElementOf =
      std::remove_pointer_t<decltype(std::declval<Container &>().data())>;

  template <class Container>
  using EnableIfContainerOf = std::enable_if_t<
      !std::is_same_v<std::remove_cv_t<Container>, Span> &&
      std::is_convertible_v<ElementOf<Container> (*)[], T (*)[]> &&
      std::is_convertible_v<decltype(std::declval<Container &>().size()),
                            std::size_t>>;

public:
  constexpr Span(T *Data, std::size_t Count) : Data(Data), Count(Count) {}

  template <std::size_t N>
  constexpr Span(T (&Array)[N]) : Data(Array), Count(N) {}

  template <class Container, class = EnableIfContainerOf<Container>>
  constexpr Span(Container &C) : Data(C.data()), Count(C.size()) {}

  template <class U,
            class = std::enable_if_t<std::is_convertible_v<U (*)[], T (*)[]>>>
  constexpr Span(const Span<U> &Other)
      : Data(Other.data()), Count(Other.size()) {}

  constexpr T *data() const { return Data; }
  constexpr std::size_t size() const { return Count; }
  constexpr std::size_t size_bytes() const { return Count * sizeof(T); }

  constexpr Span subspan(std::size_t Offset, std::size_t SubCount) const {
    return Span(Data + Offset, SubCount);
  }

private:
  T *Data;
  std::size_t Count;
};

template <class Container>
Span(Container &) -> Span<
    std::remove_pointer_t<decltype(std::declval<Container &>().data())>>;

namespace detail {
enum class MDSpanStatus { Valid, Empty, NegativeExtent, Overflow };
bool check_mdspan(MDSpanStatus Status);
} // namespace detail

// A contiguous row-major array.
template <class T, std::size_t Rank> class MDSpan {
  static_assert(Rank > 0, "mneme::MDSpan requires at least one dimension");

public:
  template <class... Dims>
  constexpr MDSpan(T *Data, Dims... Extents) noexcept : Data(Data) {
    static_assert(sizeof...(Dims) == Rank, "mneme::MDSpan rank mismatch");
    static_assert((std::is_integral_v<Dims> && ...),
                  "mneme::MDSpan requires integer dimensions");
    static_assert(((sizeof(Dims) <= sizeof(std::uint64_t)) && ...),
                  "mneme::MDSpan dimensions must fit in 64 bits");
    Shape = {static_cast<std::uint64_t>(Extents)...};
    if (((Extents < 0) || ...)) {
      Status = detail::MDSpanStatus::NegativeExtent;
      return;
    }
    if (((Extents == 0) || ...)) {
      Status = detail::MDSpanStatus::Empty;
      return;
    }

    std::size_t Product = 1;
    for (auto Dim : Shape) {
      if (Dim > SIZE_MAX / sizeof(T) / Product) {
        Status = detail::MDSpanStatus::Overflow;
        return;
      }
      Product *= Dim;
    }
    Count = Product;
  }

  constexpr T *data() const { return Data; }
  constexpr const auto &shape() const { return Shape; }
  constexpr std::size_t size() const { return Count; }
  constexpr std::size_t size_bytes() const { return Count * sizeof(T); }

private:
  T *Data;
  std::array<std::uint64_t, Rank> Shape{};
  std::size_t Count = 0;
  detail::MDSpanStatus Status = detail::MDSpanStatus::Valid;

  template <class U, std::size_t N>
  friend void name(const MDSpan<U, N> &, std::string);
  template <class U, std::size_t N>
  friend void annotate(const MDSpan<U, N> &, Metadata);
};

template <class T, class... Dims>
MDSpan(T *, Dims...) -> MDSpan<T, sizeof...(Dims)>;

// --------- User-facing API ------------------------------------------------

namespace detail {
// An empty shape requests the entire allocation at Ptr as a 1D array.
void name_impl(const void *Ptr, Span<const std::uint64_t> Shape,
               BuiltinDType DType, std::string Name);
void unsupported_tag();

std::size_t checked_bytes(std::size_t Count, std::size_t Width);
} // namespace detail

// Release a name without changing the allocation or its verification annotations.
void unname(const std::string &Name);

// Name a complete recorded allocation or a contiguous region of one.
template <class T> inline void name(T *Ptr, std::string Name) {
  static_assert(has_builtin_dtype_v<std::remove_cv_t<T>>,
                "mneme::name: T has no BuiltinDType mapping");
  detail::name_impl(Ptr, {nullptr, 0},
                    builtin_dtype_of<std::remove_cv_t<T>>::value,
                    std::move(Name));
}

template <class T> inline void name(Span<T> Region, std::string Name) {
  static_assert(has_builtin_dtype_v<std::remove_cv_t<T>>,
                "mneme::name: T has no BuiltinDType mapping");
  detail::checked_bytes(Region.size(), sizeof(T));
  const std::uint64_t Count = Region.size();
  detail::name_impl(Region.data(), {&Count, 1},
                    builtin_dtype_of<std::remove_cv_t<T>>::value,
                    std::move(Name));
}

template <class T, std::size_t Rank>
inline void name(const MDSpan<T, Rank> &Region, std::string Name) {
  static_assert(has_builtin_dtype_v<std::remove_cv_t<T>>,
                "mneme::name: T has no BuiltinDType mapping");
  if (!detail::check_mdspan(Region.Status))
    return;
  detail::name_impl(Region.data(), Region.shape(),
                    builtin_dtype_of<std::remove_cv_t<T>>::value,
                    std::move(Name));
}

struct named {
  explicit named(std::string Name) : Name(std::move(Name)) {}
  std::string Name;
};

// Apply verification settings to the view registered under this name.
void annotate(const named &Target, Metadata Md);

// Primary user API: annotate a pointer with metadata.
void annotate(const void *ptr, Metadata md);

// Annotate a sub-region beginning at ptr and spanning bytes bytes.
void annotate(const void *ptr, std::size_t bytes, Metadata md);

// Only untagged verification can fall back to bytes for an unmapped T.
template <class T,
          std::enable_if_t<!std::is_void_v<std::remove_cv_t<T>>, int> = 0>
inline void annotate(T *ptr, Metadata md = {}) {
  if constexpr (!has_builtin_dtype_v<std::remove_cv_t<T>>) {
    if (md.tag)
      return detail::unsupported_tag();
  }
  md.builtin = builtin_dtype_of<std::remove_cv_t<T>>::value;
  annotate(static_cast<const void *>(ptr), std::move(md));
}

// Annotate the elements Region views, with builtin set from T.
template <class T> inline void annotate(Span<T> Region, Metadata Md) {
  static_assert(has_builtin_dtype_v<std::remove_cv_t<T>>,
                "mneme::annotate(Span<T>, Metadata): T has no BuiltinDType "
                "mapping; use annotate(const void *, std::size_t bytes, "
                "Metadata) and set Metadata::builtin explicitly");
  Md.builtin = builtin_dtype_of<std::remove_cv_t<T>>::value;
  annotate(static_cast<const void *>(Region.data()),
           detail::checked_bytes(Region.size(), sizeof(T)), std::move(Md));
}

template <class T, std::size_t Rank>
inline void annotate(const MDSpan<T, Rank> &Region, Metadata Md) {
  if (!detail::check_mdspan(Region.Status))
    return;
  if (Md.tag) {
    name(Region, std::move(*Md.tag));
    Md.tag.reset();
  }
  annotate(Span(Region.data(), Region.size()), std::move(Md));
}

} // namespace mneme
