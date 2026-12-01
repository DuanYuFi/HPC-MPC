// Pair-local PRG striping. Each endpoint computes a disjoint range of the
// original counters, keeping one copy and delivering the same bytes to its peer.
#pragma once

#include "src/protocols/aby3/BatchedRandom.cuh"

namespace gpu_mpc::aby3 {

__global__ void generateAndSendMasks(ulonglong2 *local, ulonglong2 *remote,
                                     const MaskTile *ranges, size_t count,
                                     size_t first, size_t length, const uint64_t *base,
                                     const aes::RoundKeys *key) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < length;
       i += size_t(gridDim.x) * blockDim.x) {
    const size_t pos = first + i;
    size_t lo = 0, hi = count;
    while (lo + 1 < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (ranges[mid].wordOffset / 2 <= pos) lo = mid;
      else hi = mid;
    }
    const auto &range = ranges[lo];
    uint8_t bytes[16];
    aes::encryptCounter(bytes, *base + range.firstBlock + (pos - range.wordOffset / 2), *key);
    const auto value = make_ulonglong2(aes::loadWord(bytes), aes::loadWord(bytes + 8));
    local[pos] = value;
    remote[i] = value;
  }
}

}  // namespace gpu_mpc::aby3
