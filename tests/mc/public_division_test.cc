#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>

#include "src/protocols/aby3/Local.h"
#include "src/protocols/aby3/PublicDivision.h"

namespace {
using namespace gpu_mpc::aby3;
using Wide = __int128;
Wide magnitude(Wide n) { return n < 0 ? -n : n; }

void check(int64_t d) {
  auto [m, s] = publicDivisor(d);
  auto reciprocal = static_cast<int64_t>(element(Binary::RoundedDiv, uint64_t{1} << 53, d));
  if (!d) {
    if (m || s || reciprocal) throw std::runtime_error("zero divisor");
    return;
  }
  Wide scale = Wide{1} << (18 + s);
  if (s > 62 || magnitude(m) > (1 << 18) ||
      magnitude(Wide{m} * d - scale) * (1 << 18) > scale)
    throw std::runtime_error("normalized reciprocal relative error above 2^-18");
  if (2 * magnitude(Wide{reciprocal} * d - (Wide{1} << 53)) > magnitude(d))
    throw std::runtime_error("Q35 reciprocal is not nearest");
  int64_t high = (reciprocal + (1 << 17)) >> 18;
  int64_t low = reciprocal - high * (1 << 18);
  int64_t integer = (high + (1 << 16)) >> 17;
  int64_t fraction = high - integer * (1 << 17);
  if (magnitude(low) > (1 << 17) || magnitude(fraction) > (1 << 16) ||
      (Wide{1} << 35) * integer + (Wide{1} << 18) * fraction + low != reciprocal)
    throw std::runtime_error("incorrect centered decomposition");
}
}  // namespace

int main() {
  check(0);
  check(INT64_MIN);
  check(INT64_MAX);
  for (int i = 0; i < 63; ++i)
    for (int offset : {-1, 0, 1}) {
      auto d = (int64_t{1} << i) + offset;
      check(d);
      check(-d);
    }
  std::mt19937_64 rng(768);
  for (unsigned i = 0; i < 100000; ++i)
    check(static_cast<int64_t>(rng()) >> (i % 63));
  for (int width : {768, 1024, 1280}) {
    auto [m, s] = publicDivisor(int64_t{width} << 18);
    // Verify the two possible TruncPr outcomes on signed near-multiples
    // and at the measured pretrained sum-of-squares scale.
    for (int64_t x : {-9540189LL * 262144, -768LL * 262144 - 1, -1LL, 0LL,
                      1LL, 768LL * 262144 + 1, 9540189LL * 262144}) {
      Wide product = Wide{x} * m;
      if (magnitude(product) >= (Wide{1} << 62))
        throw std::runtime_error("GPT-2 numerator exceeds truncation domain");
      auto exact = static_cast<long double>(x) / width;
      auto approx = std::ldexp(static_cast<long double>(product), -int(s));
      for (auto result : {std::floor(approx), std::ceil(approx)})
        if (std::abs(result - exact) > 1 + std::ldexp(std::abs(exact), -18))
          throw std::runtime_error("static quotient error");
    }
  }
}
