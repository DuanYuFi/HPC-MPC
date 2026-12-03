// Compare the packed Boolean-share map with the original FM64/fxp18 circuit.
#include <array>
#include <cstdint>
#include <random>
#include <stdexcept>

#include "src/protocols/aby3/Local.h"

namespace {
using Factors = std::array<uint64_t, 2>;

uint64_t reverseLow(uint64_t x, unsigned width) {
  uint64_t out = 0;
  for (unsigned i = 0; i < width; ++i)
    out = (out << 1) | ((x >> i) & 1);
  return out;
}

Factors original(uint64_t prefix) {
  uint64_t z = (prefix ^ (prefix >> 1)) << 1;
  uint64_t shuffled = z;
  for (unsigned gap = 1; gap <= 16; gap *= 2) {
    uint64_t move = 0;
    for (unsigned j = gap; j < 64; j += 4 * gap)
      move |= ((uint64_t{1} << gap) - 1) << j;
    auto stay = shuffled & ~(move | (move << gap));
    shuffled = stay ^ ((shuffled >> gap) & move) ^ ((shuffled & move) << gap);
  }
  uint64_t even = uint32_t(shuffled), odd = shuffled >> 32;
  uint64_t parity = even;
  for (unsigned n = 16; n; n /= 2) parity ^= parity >> n;
  return {reverseLow(z, 36), ((parity & 1) ? 724 : 512) * reverseLow(odd ^ even, 18)};
}

Factors packed(uint64_t prefix) {
  Factors result;
  gpu_mpc::aby3::rsqrtFactorWords(prefix, result[0], result[1]);
  return result;
}
}  // namespace

int main() {
  std::mt19937_64 rng(196);
  // Prefix length 0 encodes zero, 1..64 cover every highest-set-bit position.
  for (unsigned length = 0; length <= 64; ++length) {
    const uint64_t prefix = length ? UINT64_MAX >> (64 - length) : 0;
    Factors expected = original(prefix);
    if (packed(prefix) != expected) throw std::runtime_error("incorrect clear factors");
    for (unsigned i = 0; i < 100; ++i) {
      uint64_t a = rng(), b = rng();
      auto x = packed(a), y = packed(b), z = packed(prefix ^ a ^ b);
      Factors reconstructed{x[0] ^ y[0] ^ z[0], x[1] ^ y[1] ^ z[1]};
      if (reconstructed != expected) throw std::runtime_error("incorrect shared factors");
    }
  }
}
