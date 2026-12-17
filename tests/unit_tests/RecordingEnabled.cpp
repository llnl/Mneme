#include "mneme/MnemeAnnotation.hpp"
#include "mneme/MnemeRuntime.hpp"
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  bool Expected = std::string_view(argv[1]) == "enabled";
  if (mneme::recording_enabled() != Expected) {
    std::cerr << "Expected recording to be " << argv[1] << '\n';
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
