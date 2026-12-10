#pragma once

#include <cstdint>

namespace mneme {

struct DiffRange {
  uint8_t *Destination;
  uint32_t Offset;
  uint32_t Size;
};

void scatterDiff(const uint8_t *Payload, const DiffRange *Ranges,
                 uint32_t Count);

} // namespace mneme
