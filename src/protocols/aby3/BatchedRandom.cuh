#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>

#include "src/protocols/aby3/Aes.cuh"
#include "src/protocols/aby3/Execution.h"

namespace gpu_mpc::aby3 {
inline void checkCuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

// Session-local memory on the worker's GPU. These allocations are never exported.
template<class T>
class MaskAllocation {
 public:
  MaskAllocation() = default;
  MaskAllocation(const MaskAllocation &) = delete;
  ~MaskAllocation() { if (data_) cudaFree(data_); }
  void allocate(size_t n) {
    if (n > std::numeric_limits<size_t>::max() / sizeof(T))
      throw std::overflow_error("mask allocation too large");
    if (n) checkCuda(cudaMalloc(&data_, n * sizeof(T)), "allocate private PRG storage");
  }
  T *get() const { return data_; }
 private:
  T *data_ = nullptr;
};

// SP 800-108 counter mode with AES-CMAC. The fixed input is one full
// block: BE32(i) || "ABY3PRG" || 0x00 || BE32(128 * lanes). Empty context.
inline std::vector<aes::RoundKeys> expandPairKeys(const PairKey &key, unsigned lanes) {
  if (!lanes || lanes > 64 || (lanes & (lanes - 1)))
    throw std::invalid_argument("PRG lanes must be a power of two from 1 to 64");
  uint8_t raw[16];
  aes::loadKey(raw, key[0], key[1]);
  const auto master = aes::expandKey(raw);
  if (lanes == 1) return {master};
  auto encrypt = [&](uint8_t block[16]) {
    for (int i = 0; i < 16; ++i) block[i] ^= master.bytes[0][i];
    for (int r = 1; r <= 10; ++r) aes::encryptRound(block, master.bytes[r], r == 10);
  };
  uint8_t k1[16]{};
  encrypt(k1);
  // CMAC subkey K1 = dbl(AES_K(0)), big-endian GF(2^128).
  const uint8_t reduction = 0x87 & -(k1[0] >> 7);
  for (int i = 0; i < 15; ++i) k1[i] = (k1[i] << 1) | (k1[i + 1] >> 7);
  k1[15] = (k1[15] << 1) ^ reduction;
  std::vector<aes::RoundKeys> expanded;
  expanded.reserve(lanes);
  for (unsigned lane = 0; lane < lanes; ++lane) {
    uint8_t block[16] = {0, 0, 0, uint8_t(lane + 1), 'A', 'B', 'Y', '3', 'P', 'R', 'G', 0,
                         0, 0, uint8_t((128 * lanes) >> 8), uint8_t(128 * lanes)};
    for (int i = 0; i < 16; ++i) block[i] ^= k1[i];
    encrypt(block);
    expanded.push_back(aes::expandKey(block));
  }
  return expanded;
}

static __global__ void generatePairMasks(uint64_t *out, const MaskTile *tiles, size_t count,
                                        uint64_t base, const uint64_t *deviceBase,
                                        const aes::RoundKeys *keys, unsigned laneMask) {
  if (deviceBase) base = *deviceBase;
  for (size_t i = blockIdx.x; i < count; i += gridDim.x) {
    const MaskTile tile = tiles[i];
    if (threadIdx.x >= tile.blocks) continue;
    uint8_t bytes[16];
    uint64_t counter = base + tile.firstBlock + threadIdx.x;
    auto lane = (counter / maskTileBlocks) & laneMask;
    aes::encryptCounter(bytes, counter, keys[lane]);
    auto word = tile.wordOffset + 2 * threadIdx.x;
    out[word] = aes::loadWord(bytes);
    out[word + 1] = aes::loadWord(bytes + 8);
  }
}

// Entries are whole contiguous draws. The output word offsets are sorted and
// densely packed even when the global AES counters have intervening draws.
static __global__ void generateMaskRanges(uint64_t *out, const MaskTile *ranges,
                                         size_t count, size_t blocks, const uint64_t *base,
                                         const aes::RoundKeys *key) {
  for (size_t block = blockIdx.x; block * maskTileBlocks < blocks; block += gridDim.x) {
    size_t pos = block * maskTileBlocks + threadIdx.x;
    if (pos >= blocks) continue;
    size_t lo = 0, hi = count;
    while (lo + 1 < hi) {
      size_t mid = lo + (hi - lo) / 2;
      if (ranges[mid].wordOffset / 2 <= pos) lo = mid;
      else hi = mid;
    }
    auto range = ranges[lo];
    uint8_t bytes[16];
    aes::encryptCounter(bytes, *base + range.firstBlock + (pos - range.wordOffset / 2), *key);
    out[2 * pos] = aes::loadWord(bytes);
    out[2 * pos + 1] = aes::loadWord(bytes + 8);
  }
}

class PeerMasks {
 public:
  void initialize(const std::vector<MaskTile> &tiles, size_t words, const PairKey &key,
                  bool doubleBuffer, unsigned lanes) {
    count_ = tiles.size();
    if (!count_) return;
    tiles_.allocate(count_);
    checkCuda(cudaMemcpy(tiles_.get(), tiles.data(), count_ * sizeof(MaskTile),
                         cudaMemcpyHostToDevice), "upload PRG tiles");
    auto expanded = expandPairKeys(key, lanes);
    laneMask_ = lanes - 1;
    keys_.allocate(lanes);
    checkCuda(cudaMemcpy(keys_.get(), expanded.data(), lanes * sizeof(aes::RoundKeys), cudaMemcpyHostToDevice),
              "upload private round keys");
    arenas_[0].allocate(words);
    if (doubleBuffer) arenas_[1].allocate(words);
  }
  void generate(unsigned slot, uint64_t base, cudaStream_t stream, const uint64_t *deviceBase = nullptr) const {
    if (!count_) return;
    auto grid = static_cast<unsigned>(std::min<size_t>(count_, 65535));
    generatePairMasks<<<grid, maskTileBlocks, 0, stream>>>(arenas_[slot].get(), tiles_.get(),
                                                          count_, base, deviceBase, keys_.get(), laneMask_);
    checkCuda(cudaGetLastError(), "launch batched pairwise PRG");
  }
  uint64_t *view(unsigned slot, size_t offset) const {
    auto *base = arenas_[slot].get();
    return base ? base + offset : nullptr;
  }
 private:
  size_t count_ = 0;
  unsigned laneMask_ = 0;
  MaskAllocation<aes::RoundKeys> keys_;
  MaskAllocation<MaskTile> tiles_;
  std::array<MaskAllocation<uint64_t>, 2> arenas_;
};
}  // namespace gpu_mpc::aby3
