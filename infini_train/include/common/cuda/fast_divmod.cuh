#pragma once

#include <cstdint>

namespace infini_train::common::cuda {

// Unsigned 32-bit reciprocal division/modulo (Granlund-Montgomery / Warren).
// Kept as a pure POD aggregate so it passes by value into CUDA kernels without
// non-template member function definitions in a header.
struct FastDivMod {
  uint32_t divisor = 1;
  uint32_t multiplier = 0;
  uint32_t shift = 0;
};

inline FastDivMod MakeFastDivMod(uint32_t divisor) {
  FastDivMod fdm;
  if (divisor <= 1U) {
    fdm.divisor = 1U;
    fdm.multiplier = 0U;
    fdm.shift = 0U;
    return fdm;
  }
  uint32_t shift = 0U;
  uint32_t v = divisor - 1U;
  while ((v >> 1U) != 0U) {
    v >>= 1U;
    ++shift;
  }
  const uint64_t num =
      ((uint64_t{1} << (shift + 1U)) - static_cast<uint64_t>(divisor)) << 32U;
  fdm.divisor = divisor;
  fdm.multiplier = static_cast<uint32_t>((num / divisor) + 1ULL);
  fdm.shift = shift;
  return fdm;
}

__host__ __device__ __forceinline__ void DivMod(const FastDivMod &fdm,
                                                uint32_t n, uint32_t &q,
                                                uint32_t &r) {
  if (fdm.divisor == 1U) {
    q = n;
    r = 0U;
    return;
  }
  const uint32_t t = static_cast<uint32_t>(
      (static_cast<uint64_t>(n) * static_cast<uint64_t>(fdm.multiplier)) >>
      32U);
  q = (t + ((n - t) >> 1U)) >> fdm.shift;
  r = n - q * fdm.divisor;
}

}  // namespace infini_train::common::cuda
