#pragma once

#include <cstdint>

namespace gpu_mpc::aby3 {
struct PublicDivisor {
  int64_t multiplier;
  unsigned shift;
};

// For a public fxp18 denominator word D, return m,s approximating 2^18/D
// by m/2^s. Zero follows the zero result of the existing reciprocal circuit.
inline PublicDivisor publicDivisor(uint64_t word) {
  bool negative = word >> 63;
  uint64_t d = negative ? -word : word;
  if (!d) return {0, 0};

  // Normalize before rounding so the coefficient has 18 significant bits
  // regardless of the public divisor. For a nonzero shift, TruncPr requires
  // -2^62 <= X*m < 2^62. Cancelling powers of two increases the headroom.
  unsigned shift = d > 1 ? 63 - __builtin_clzll(d - 1) : 0;
  auto scale = static_cast<unsigned __int128>(1) << (18 + shift);
  int64_t m = static_cast<int64_t>((scale + d / 2) / d);
  while (shift && !(m & 1)) {
    m /= 2;
    --shift;
  }
  return {negative ? -m : m, shift};
}
}  // namespace gpu_mpc::aby3
