#pragma once
#include <cstdint>

namespace gpu_mpc::aby3 {
// Bounded register program for a single same-shape local FM64 phase. Load
// and Store refer to the relocated pointer arguments following the bytecode.
enum class Word : uint8_t {
  Load,
  Store,
  Literal,
  Add,
  Sub,
  Mul,
  And,
  Xor,
  Left,
  Right,
  Arithmetic,
  Select
};
struct WordOp {
  Word op;
  uint8_t a, b, c;
  uint32_t reserved{};
  uint64_t literal{};
};
static_assert(sizeof(WordOp) == 16);
constexpr unsigned maxWordOps = 96;
} // namespace gpu_mpc::aby3
