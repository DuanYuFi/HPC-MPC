// AES-128 on one counter block per thread. Match the little-endian 128-bit
// key and block representation passed by CpuSession to YACL FillPRand.
#pragma once

#include <cstdint>

namespace gpu_mpc::aby3::aes {
__host__ __device__ inline uint8_t xtime(uint8_t x) {
  return (x << 1) ^ (0x1b & -(x >> 7));
}

__host__ __device__ inline uint8_t multiply(uint8_t a, uint8_t b) {
  uint8_t result = 0;
  for (int i = 0; i < 8; ++i) {
    result ^= a & -(b & 1);
    a = xtime(a);
    b >>= 1;
  }
  return result;
}

__host__ __device__ inline uint8_t rotate(uint8_t x, unsigned bits) {
  return (x << bits) | (x >> (8 - bits));
}

__host__ __device__ inline uint8_t square(uint8_t x) {
  unsigned y = ((x & 8u) << 3) | ((x & 4u) << 2) | ((x & 2u) << 1) | (x & 1u);
  y ^= 0x1bu & -((x >> 4) & 1u);
  y ^= 0x6cu & -((x >> 5) & 1u);
  y ^= 0xabu & -((x >> 6) & 1u);
  y ^= 0x9au & -((x >> 7) & 1u);
  return y;
}
__host__ __device__ inline uint8_t subByte(uint8_t x) {
  uint8_t x2 = square(x);
  uint8_t x3 = multiply(x2, x);
  uint8_t x12 = square(square(x3));
  uint8_t x15 = multiply(x12, x3);
  uint8_t x240 = square(square(square(square(x15))));
  uint8_t inverse = multiply(multiply(x240, x12), x2);
  return inverse ^ rotate(inverse, 1) ^ rotate(inverse, 2) ^
         rotate(inverse, 3) ^ rotate(inverse, 4) ^ 0x63;
}

__host__ __device__ inline void advanceKey(uint8_t key[16], uint8_t rcon) {
  uint8_t last[4] = {uint8_t(subByte(key[13]) ^ rcon), subByte(key[14]),
                     subByte(key[15]), subByte(key[12])};
  for (int i = 0; i < 4; ++i) key[i] ^= last[i];
  for (int i = 4; i < 16; ++i) key[i] ^= key[i - 4];
}

struct RoundKeys { uint8_t bytes[11][16]; };

__host__ __device__ inline void loadKey(uint8_t key[16], uint64_t high, uint64_t low) {
  for (int i = 0; i < 8; ++i) {
    key[i] = low >> (8 * i);
    key[8 + i] = high >> (8 * i);
  }
}

inline RoundKeys expandKey(const uint8_t raw[16]) {
  RoundKeys keys;
  for (int i = 0; i < 16; ++i) keys.bytes[0][i] = raw[i];
  uint8_t rcon = 1;
  for (int round = 1; round <= 10; ++round) {
    for (int i = 0; i < 16; ++i) keys.bytes[round][i] = keys.bytes[round-1][i];
    advanceKey(keys.bytes[round], rcon);
    rcon = xtime(rcon);
  }
  return keys;
}

__device__ inline void startCounter(uint8_t state[16], uint64_t counter, const uint8_t key[16]) {
  for (int i = 0; i < 8; ++i) {
    state[i] = uint8_t(counter >> (8 * i)) ^ key[i];
    state[8 + i] = key[8 + i];
  }
}

__host__ __device__ inline void encryptRound(uint8_t state[16], const uint8_t key[16], bool last) {
  uint8_t shifted[16];
  for (int col = 0; col < 4; ++col)
    for (int row = 0; row < 4; ++row)
      shifted[4 * col + row] = subByte(state[4 * ((col + row) % 4) + row]);
  for (int col = 0; col < 4; ++col) {
    const uint8_t *c = shifted + 4 * col;
    uint8_t sum = c[0] ^ c[1] ^ c[2] ^ c[3];
    for (int row = 0; row < 4; ++row) {
      uint8_t v = c[row];
      if (!last) v ^= sum ^ xtime(c[row] ^ c[(row + 1) % 4]);
      state[4 * col + row] = v ^ key[4 * col + row];
    }
  }
}

__device__ inline void encryptCounter(uint8_t state[16], uint64_t counter,
                                      uint64_t highKey, uint64_t lowKey) {
  uint8_t key[16];
  loadKey(key, highKey, lowKey);
  startCounter(state, counter, key);
  uint8_t rcon = 1;
  for (int round = 1; round <= 10; ++round) {
    advanceKey(key, rcon);
    rcon = xtime(rcon);
    encryptRound(state, key, round == 10);
  }
}

__device__ inline void encryptCounter(uint8_t state[16], uint64_t counter, const RoundKeys &keys) {
  startCounter(state, counter, keys.bytes[0]);
  for (int round = 1; round <= 10; ++round) encryptRound(state, keys.bytes[round], round == 10);
}

__device__ inline uint64_t loadWord(const uint8_t *bytes) {
  uint64_t word = 0;
  for (int i = 0; i < 8; ++i) word |= uint64_t(bytes[i]) << (8 * i);
  return word;
}
}  // namespace gpu_mpc::aby3::aes
