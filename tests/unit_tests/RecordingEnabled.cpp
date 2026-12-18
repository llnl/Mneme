#include "mneme/MnemeAnnotation.hpp"
#include "mneme/MnemeRuntime.hpp"
#include <iostream>
#include <stdexcept>
#include <string_view>

template <class Error, class View>
bool checkView(const View &Region, bool ShouldThrow) {
  auto Check = [ShouldThrow](auto Operation) {
    try {
      Operation();
      return !ShouldThrow;
    } catch (const Error &) {
      return ShouldThrow;
    }
  };
  return Check([&] { mneme::name(Region, "test"); }) &&
         Check([&] { mneme::annotate(Region, {}); }) &&
         Check([&] { mneme::annotate(Region, {.tag = "test"}); });
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  bool Expected = std::string_view(argv[1]) == "enabled";
  if (mneme::recording_enabled() != Expected) {
    std::cerr << "Expected recording to be " << argv[1] << '\n';
    return 1;
  }

  double *Ptr = nullptr;
  if (!checkView<std::invalid_argument>(mneme::MDSpan(Ptr, 2, 0), Expected) ||
      !checkView<std::invalid_argument>(mneme::MDSpan(Ptr, SIZE_MAX, 2, 0),
                                        Expected) ||
      !checkView<std::invalid_argument>(mneme::MDSpan(Ptr, 2, -1), Expected) ||
      !checkView<std::overflow_error>(mneme::MDSpan(Ptr, SIZE_MAX, 2), Expected)) {
    std::cerr << "Unexpected MDSpan validation result\n";
    return 1;
  }

  mneme::unname("missing");

  bool Rejected = false;
  try {
    mneme::annotate(mneme::named("missing"), {.threshold = 0.1});
  } catch (const std::invalid_argument &) {
    Rejected = true;
  }
  if (Rejected != Expected) {
    std::cerr << "Unexpected result for an unknown named array\n";
    return 1;
  }

  struct Particle {};
  Particle Value;
  mneme::Metadata Md;
  Md.tag = "particle";
  try {
    mneme::annotate(&Value, Md);
  } catch (const std::invalid_argument &) {
    return Expected ? 0 : 1;
  }
  if (Expected) {
    std::cerr << "Accepted a named array with an unsupported type\n";
    return 1;
  }
  return 0;
}
