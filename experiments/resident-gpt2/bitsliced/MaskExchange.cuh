#pragma once
#include "src/protocols/aby3/BatchedRandom.cuh"
#include "Circuit.cuh"

namespace gpu_mpc::aby3 {

__device__ inline uint64_t packedCounter(size_t pos, const MaskTile *ranges,
                                         size_t count, uint64_t base) {
  size_t lo = 0, hi = count;
  while (lo + 1 < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (ranges[mid].wordOffset / 2 <= pos) lo = mid;
    else hi = mid;
  }
  const auto &range = ranges[lo];
  return base + range.firstBlock + (pos - range.wordOffset / 2);
}

__global__ void generateAndSendMasks(ulonglong2 *local, ulonglong2 *remote,
                                     const MaskTile *ranges, size_t count,
                                     size_t first, size_t length, const uint64_t *base,
                                     const aes::RoundKeys *key) {
  using namespace bitsliced;
  __shared__ uint32_t schedule[11][8];
  if (threadIdx.x < 11) {
    unsigned round = threadIdx.x;
    uint32_t q[8];
    for (int col = 0; col < 4; ++col) {
      const auto *k = key->bytes[round] + 4 * col;
      q[2 * col] = q[2 * col + 1] = uint32_t(k[0]) | uint32_t(k[1]) << 8
                                      | uint32_t(k[2]) << 16 | uint32_t(k[3]) << 24;
    }
    br_aes_ct_ortho(q);
    for (int bit = 0; bit < 8; ++bit) schedule[round][bit] = q[bit];
  }
  __syncthreads();

  // Each warp handles two consecutive groups of 32 counters. Packed output
  // indices may cross a draw boundary, so each counter has its own lookup.
  size_t thread = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  for (size_t i = (thread / 32) * 64 + thread % 32; i < length;
       i += 2 * size_t(gridDim.x) * blockDim.x) {
    uint64_t a = packedCounter(first + i, ranges, count, *base);
    uint64_t b = i + 32 < length ? packedCounter(first + i + 32, ranges, count, *base) : a;
    uint32_t q[8] = {uint32_t(a), uint32_t(b), uint32_t(a >> 32), uint32_t(b >> 32)};
    br_aes_ct_ortho(q);
    add_round_key(q, schedule[0]);
    for (int round = 1; round <= 10; ++round) {
      br_aes_ct_bitslice_Sbox(q);
      shift_rows(q);
      if (round < 10) mix_columns(q);
      add_round_key(q, schedule[round]);
    }
    br_aes_ct_ortho(q);
    const auto pack = [](uint32_t low, uint32_t high) { return uint64_t(high) << 32 | low; };
    auto x = make_ulonglong2(pack(q[0], q[2]), pack(q[4], q[6]));
    local[first + i] = remote[i] = x;
    if (i + 32 < length) {
      auto y = make_ulonglong2(pack(q[1], q[3]), pack(q[5], q[7]));
      local[first + i + 32] = remote[i + 32] = y;
    }
  }
}
}  // namespace gpu_mpc::aby3
