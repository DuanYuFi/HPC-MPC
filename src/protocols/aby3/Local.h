#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define ABY3_HD __host__ __device__
#else
#define ABY3_HD
#endif

namespace gpu_mpc::aby3 {
enum class Binary { Add, Sub, Matmul, Mul, And, Xor, Left, Right, RoundedDiv };
enum class ShiftKind { Arithmetic, Right, Left };
struct Shift { unsigned bits; ShiftKind kind = ShiftKind::Arithmetic; };

ABY3_HD inline uint64_t element(Binary op, uint64_t x, uint64_t y) {
  switch (op) {
    case Binary::Add: return x + y;
    case Binary::Sub: return x - y;
    case Binary::Mul: return x * y;
    case Binary::And: return x & y;
    case Binary::Xor: return x ^ y;
    case Binary::Left: return y < 64 ? x << y : 0;
    case Binary::Right: return y < 64 ? x >> y : 0;
    case Binary::RoundedDiv: {
      // Public signed division rounded to nearest, ties away from zero.
      // Unsigned magnitudes also cover INT64_MIN without signed overflow.
      if (!y) return 0;
      uint64_t a = x >> 63 ? -x : x, b = y >> 63 ? -y : y;
      uint64_t q = a / b, r = a % b;
      q += r >= b - r;
      return (x ^ y) >> 63 ? -q : q;
    }
    default: return 0;  // Matmul has its own kernel.
  }
}

ABY3_HD inline uint64_t shiftWord(uint64_t value, Shift op) {
  if (op.bits == 0) return value;
  if (op.kind == ShiftKind::Left) return value << op.bits;
  uint64_t shifted = value >> op.bits;
  if (op.kind == ShiftKind::Arithmetic)
    shifted |= (0 - (value >> 63)) << (64 - op.bits);
  return shifted;
}

// The reconstructed z is zero or one-hot. For bit j < 36 the old rsqrt
// normalization factor was 1 << (35-j), and its correction factor was
// (j even ? 724 : 512) << (17-j/2). Extending these columns by XOR maps
// arbitrary Boolean share words locally and also covers z == 0.
struct RsqrtFactors {};
ABY3_HD inline void rsqrtFactorWords(uint64_t prefix, uint64_t &normalization,
                                     uint64_t &correction) {
  uint64_t z = (prefix ^ (prefix >> 1)) << 1;
  normalization = 0;
  correction = 0;
  for (unsigned k = 0; k < 18; ++k) {
    uint64_t even = (z >> (2 * k)) & 1;
    uint64_t odd = (z >> (2 * k + 1)) & 1;
    normalization |= (2 * even + odd) << (34 - 2 * k);
    correction ^= ((724 * even) ^ (512 * odd)) << (17 - k);
  }
}

struct RotateRows { uint64_t period; };

// Contiguous runs contributed by the two operands in each outer slice.
struct Join {
  size_t left, total;
  ABY3_HD uint64_t get(size_t i, const uint64_t *a, const uint64_t *b) const {
    size_t row = i / total, col = i % total;
    return col < left ? a[row * left + col] : b[row * (total - left) + col - left];
  }
};

// Affine source index for a static row-major output. An empty map is identity.
struct Layout {
  static constexpr size_t maxRank = 8;
  size_t rank = 0, offset = 0;
  size_t dimensions[maxRank]{}, strides[maxRank]{};

  ABY3_HD size_t source(size_t index) const {
    if (!rank) return index + offset;
    size_t result = offset;
    for (size_t axis = rank; axis-- > 0;) {
      result += (index % dimensions[axis]) * strides[axis];
      index /= dimensions[axis];
    }
    return result;
  }
};
}  // namespace gpu_mpc::aby3
#undef ABY3_HD
