#pragma once

#include <cstdint>

namespace gpu_mpc::aby3 {
// SPU FM64/fxp18 saturates to the signed comparison-safe range.
#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t encodeFloat(double value) {
  constexpr int64_t limit = int64_t{1} << 62;
  double scaled = value * 0x1p18;
  if (scaled != scaled) return 0;
  if (scaled >= double(limit)) return limit - 1;
  if (scaled <= -double(limit)) return uint64_t(-limit);
  return uint64_t(static_cast<int64_t>(scaled));
}
#ifdef __CUDACC__
__host__ __device__
#endif
inline float decodeFloat(uint64_t word) {
  return static_cast<float>(static_cast<double>(static_cast<int64_t>(word)) * 0x1p-18);
}
}  // namespace gpu_mpc::aby3
