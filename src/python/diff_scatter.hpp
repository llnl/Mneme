#pragma once

#include <cstdint>

namespace mneme::python {

struct DiffPatch {
  uint8_t *Destination;
  uint32_t Offset;
  uint32_t Size;
};

void scatterDiff(const uint8_t *Payload, const DiffPatch *Patches,
                 uint32_t Count);

} // namespace mneme::python
