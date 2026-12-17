#include "mneme/MnemeRuntime.hpp"

extern "C" bool mneme_recording_enabled() __attribute__((weak));

namespace mneme {

bool recording_enabled() {
  return mneme_recording_enabled && mneme_recording_enabled();
}

} // namespace mneme
