#pragma once

namespace mneme {

// Reports whether recording is enabled for this rank. Individual kernel
// launches still depend on filters, sampling and recording scopes.
[[nodiscard]] bool recording_enabled();

} // namespace mneme
