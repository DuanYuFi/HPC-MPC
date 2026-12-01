#include "src/protocols/aby3/Gelu.h"
#include "src/pphlo_to_hal/native/Lowering.h"

namespace gpu_mpc::aby3 {
using namespace lowering;
namespace {
// Compare one FM64 word to several public signed cutoffs. Each tensor row
// carries one threshold; the parallel-prefix tree computes unsigned borrow
// after flipping the sign bit in both operands.
Values thresholdBits(Lower &l, Value x, ArrayRef<int64_t> cutoffs, Value &negative) {
  Value binary = l.share(x, 'B');
  auto word = l.b.getI64Type();
  auto bit = l.b.getI1Type();
  negative = l.shr(binary, 63, bit);
  constexpr int64_t sign = INT64_MIN;
  Value biased = l.bits("xor", binary, l.raw(x, sign), word);
  Values rows(cutoffs.size(), biased), publicRows;
  for (int64_t cutoff : cutoffs)
    publicRows.push_back(l.raw(x, cutoff ^ sign));
  Value input = l.cat(rows, 0), bounds = l.cat(publicRows, 0);
  Value borrow = l.bits("and", l.invert(input), bounds, word);
  Value equal = l.invert(l.bits("xor", input, bounds, word));
  for (int width = 1; width < 64; width *= 2) {
    Value lower = l.bits("and", equal, l.shl(borrow, width), word);
    borrow = l.bits("xor", borrow, lower, word);
    if (width < 32)
      equal = l.bits("and", equal, l.shl(equal, width), word);
  }
  Value predicates = l.shr(borrow, 63, bit);
  int64_t count = tensor(x).getNumElements();
  Values result;
  for (int64_t i = 0; i < int64_t(cutoffs.size()); ++i)
    result.push_back(l.section(predicates, 0, i * count, (i + 1) * count));
  return result;
}

Value piecewiseGelu(Lower &l, Value x, StringRef mode) {
  bool shared = mode.ends_with("-shared");
  constexpr int64_t scale = 1 << 18;
  auto weighted = [&](Value v, double c) {
    return l.mul(v, l.literal(x, c), l.b.getI64Type());
  };
  auto gate = [&](Value bit, Value v) { return l.mul(v, bit, dtype(x)); };
  auto difference = [&](Value a, Value b) { return l.bits("xor", a, b, l.b.getI1Type()); };
  Value sign;
  if (mode.starts_with("bolt")) {
    constexpr int64_t radius = 27 * scale / 10;
    Value inside, magnitude, relu;
    if (shared) {
      auto flags = thresholdBits(l, x, {-radius, radius + 1}, sign);
      inside = difference(flags[0], flags[1]);
    } else {
      sign = l.msb(x);
    }
    Value negativePart = gate(sign, x);
    relu = l.sub(x, negativePart);
    magnitude = l.sub(relu, negativePart);
    if (!shared)
      inside = l.less(magnitude, l.raw(x, radius + 1));
    // Bound even the inactive polynomial lanes before fixed-point products.
    Value z = gate(inside, magnitude);
    Value linear = l.fmul(z, l.literal(x, 0.14439048359960427));
    Value u = l.add(l.fmul(l.add(linear, l.literal(x, -0.7077117131613893)), z),
                    l.literal(x, 4.5702822654246535));
    Value correction = l.add(l.fmul(l.add(l.add(u, linear), l.literal(x, -8.15444702051307)), u),
                             l.literal(x, 16.382265425072532));
    // GELU(x)-ReLU(x) = evenPolynomial(|x|) - |x|/2.
    return l.add(relu, gate(inside, l.sub(correction, l.trunc(z, dtype(x), 1))));
  }
  // Strict comparisons at the first two knots, inclusive at the right knot.
  SmallVector<int64_t> cuts{-4 * scale, -(195 * scale / 100), 3 * scale + 1};
  Values flags;
  if (shared)
    flags = thresholdBits(l, x, cuts, sign);
  else
    for (auto cut : cuts)
      flags.push_back(l.less(x, l.raw(x, cut)));
  Value z = gate(difference(flags[0], flags[2]), x);
  Value z2 = l.square(z), z3 = l.fmul(z, z2), z4 = l.square(z2), z6 = l.square(z3);
  Value cubic = l.add(weighted(z3, -0.011034134030615728), weighted(z2, -0.11807612951181953));
  cubic = l.add(l.trunc(l.add(cubic, weighted(z, -0.42226581151983866)), dtype(x)),
                l.literal(x, -0.5054031199708174));
  Value even = l.add(weighted(z6, 0.0018067462606141187), weighted(z4, -0.037688200365904236));
  even = l.add(even, l.add(weighted(z2, 0.3603292692789629), weighted(z, 0.5)));
  even = l.add(l.trunc(even, dtype(x)), l.literal(x, 0.008526321541038084));
  return l.add(gate(l.invert(flags[2]), x),
               l.add(gate(difference(flags[0], flags[1]), cubic),
                     gate(difference(flags[1], flags[2]), even)));
}

} // namespace

void expandGelu(mlir::ModuleOp module, const Protocol &protocol) {
  module.walk([&](Operation *op) {
    auto mode = llvm::StringSwitch<StringRef>(op->getName().getStringRef())
        .Case("hal.gelu_a", "bolt")
        .Case("hal.gelu_bolt_shared_a", "bolt-shared")
        .Case("hal.gelu_puma_a", "puma")
        .Case("hal.gelu_puma_shared_a", "puma-shared")
        .Default("");
    if (mode.empty()) return;
    OpBuilder builder(op);
    Lower lower(builder, protocol, op->getLoc());
    Value value = piecewiseGelu(lower, op->getOperand(0), mode);
    op->getResult(0).replaceAllUsesWith(value);
    op->erase();
  });
}
} // namespace gpu_mpc::aby3
