// Adapted from SPU 0.9.3b0 fxp_base.cc and fxp_approx.cc.
// Copyright 2021 Ant Group Co., Ltd. SPDX-License-Identifier: Apache-2.0.
#include "src/pphlo_to_hal/native/Lowering.h"
#include "src/protocols/aby3/Encode.h"
#include "src/protocols/aby3/PublicDivision.h"

namespace gpu_mpc::lowering {
Value Lower::publicMath(StringRef name, ValueRange args) {
  return one(
      "public", args, withRep(tensor(args.front()), 'P'),
      {b.getNamedAttr("semantic", b.getStringAttr(("public_" + name).str()))});
}
Value Lower::prefixOr(Value x) {
  for (int n = 1; n < 64; n *= 2)
    x = bitOr(x, shr(x, n));
  return x;
}
Value Lower::reverseLow(Value x, int width, Type dt) {
  Value result;
  for (int i = 0; i < width; ++i) {
    Value bit = bits("and", shr(x, i), raw(x, 1), dt);
    Value term = shl(bit, width - 1 - i);
    result = result ? bits("xor", result, term, dt) : term;
  }
  return result;
}
Value Lower::popcount(Value x, int width, Type dt) {
  Values terms;
  for (int i = 0; i < width; ++i)
    terms.push_back(bits("and", shr(x, i), raw(x, 1), dt));
  while (terms.size() > 1) {
    Values next;
    for (size_t i = 0; i + 1 < terms.size(); i += 2)
      next.push_back(add(terms[i], terms[i + 1]));
    if (terms.size() % 2)
      next.push_back(terms.back());
    terms = std::move(next);
  }
  return terms.front();
}
Value Lower::polynomial(Value x, ArrayRef<double> coeff, bool positive) {
  Values powers{x};
  while (powers.size() < coeff.size() - 1) {
    Value last = powers.back();
    size_t n = std::min(powers.size(), coeff.size() - 1 - powers.size());
    for (size_t j = 0; j < n; ++j)
      powers.push_back(fmul(powers[j], last, positive));
  }
  Value acc =
      mul(literal(x, 1), literal(x, float(coeff.front())), b.getI64Type());
  for (size_t i = 1; i < coeff.size(); ++i)
    acc = add(acc,
              mul(powers[i - 1], literal(x, float(coeff[i])), b.getI64Type()));
  return trunc(acc, dtype(x), 18, positive);
}
Value Lower::exponential(Value x) {
  if (rep(x) == 'P')
    return publicMath("exp", x);
  Value v = add(trunc(x, dtype(x), 8), literal(x, 1));
  for (int i = 0; i < 8; ++i)
    v = square(v);
  return v;
}
Value Lower::logarithm(Value x) {
  if (rep(x) == 'P')
    return publicMath("log", x);
  Value prefix = prefixOr(x), count = popcount(prefix, 38, b.getI64Type());
  Value high = bits("xor", prefix, shr(prefix, 1), dtype(x));
  Value z = sub(fmul(x, reverseLow(high, 37, dtype(x))), literal(x, 1));
  Value p = polynomial(z,
                       {0, .9999964239, -.4998741238, .3317990258, -.2407338084,
                        .1676540711, -.0953293897, .0360884937, -.0064535442},
                       true);
  return add(p, fmul(shl(sub(count, raw(x, 19)), 18, dtype(x)),
                     literal(x, std::log(2.))));
}
Value Lower::reciprocal(Value x, Value numerator, bool positive) {
  if (rep(x) == 'P' && (!numerator || rep(numerator) == 'P'))
    return numerator ? publicMath("div", {numerator, x})
                     : publicMath("reciprocal", x);
  Value sign = positive ? Value() : msb(x);
  Value mag = positive ? x : select(sign, neg(x), x);
  Value prefix = prefixOr(mag);
  Value factor =
      reverseLow(bits("xor", prefix, shr(prefix, 1), dtype(x)), 36, dtype(x));
  Value c = fmul(mag, factor, true), one = literal(x, 1);
  Value w = sub(literal(x, 2.9142f), mul(c, raw(x, 2)));
  Value err = sub(one, fmul(c, w, true));
  Value r = fmul(w, add(err, one), true);
  r = fmul(r, add(square(err), one), true);
  if (numerator)
    r = fmul(r, numerator, positive);
  r = fmul(r, factor, positive || !numerator);
  return positive ? r : select(sign, neg(r), r);
}
Value Lower::divide(Value x, Value y) {
  // Optional public division profile. No party branches on the numerator.
  if (fixed(x) && fixed(y) && rep(x) != 'P' && rep(y) == 'P' &&
      profile.named("round_div_pp")) {
    x = share(x, 'A');
    Value source = y;
    while (auto *op = source.getDefiningOp()) {
      StringRef name = op->getName().getStringRef();
      if (name != "hal.broadcast_to" && name != "hal.reshape")
        break;
      source = op->getOperand(0);
    }
    if (auto c = source.getDefiningOp<hal::Constant>()) {
      auto fp = dyn_cast<DenseFPElementsAttr>(c.getValue());
      if (fp && fp.isSplat()) {
        // Use exactly the denominator that FM64/fxp18 encodes, including
        // truncation toward zero and the saturation endpoints.
        auto word = aby3::encodeFloat(fp.getSplatValue<APFloat>().convertToDouble());
        auto [m, shift] = aby3::publicDivisor(word);
        if (!m)
          return share(literal(x, 0), 'A');
        Value product = m == 1 ? x : mul(x, raw(x, m),
                                         shift ? b.getI64Type() : dtype(x));
        return shift ? trunc(product, dtype(x), shift) : product;
      }
    }
    // A public tensor can contain different signed divisors in each lane.
    // M = round(2^53 / D) represents 1/y at scale 2^35 (M=0 for D=0).
    // Using centered limbs avoids multiplying the secret by the entire M.
    Type i64 = b.getI64Type();
    Value d = one("bitcast", y, like(y, i64));
    Value scale = raw(y, int64_t{1} << 53);
    if (auto *kernel = profile.find("ring.round_div", {scale, d})) {
      Value m = invoke(*kernel, {scale, d}, {like(y, i64)},
                       b.getDictionaryAttr({})).front();
      Value hi = trunc(add(m, raw(y, 1 << 17)), i64, 18);
      Value lo = sub(m, shl(hi, 18));
      Value integer = trunc(add(hi, raw(y, 1 << 16)), i64, 17);
      Value fraction = sub(hi, shl(integer, 17));
      // |fraction| <= 2^16 and |lo| <= 2^17. Only these two products
      // require the signed TruncPr range. The integer part is exact in FM64.
      // For nonzero D, the error is < 2 + |X|/2^36 encoded units.
      Value integralPart = mul(x, integer);
      Value highPart = trunc(mul(x, fraction, i64), dtype(x), 17);
      Value lowPart = trunc(mul(x, lo, i64), dtype(x), 35);
      return add(integralPart, add(highPart, lowPart));
    }
  }
  if (fixed(x))
    return reciprocal(y, x);
  Value sx = msb(x), sy = msb(y);
  Value ax = select(sx, neg(x), x), ay = select(sy, neg(y), y);
  Value q = dtypeCast(
      reciprocal(dtypeCast(ay, b.getF32Type()), dtypeCast(ax, b.getF32Type())),
      dtype(x));
  Value approx = mul(ay, q);
  q = sub(add(q, invert(less(ax, add(approx, ay)))), less(ax, approx));
  return select(bits("xor", sx, sy, b.getI1Type()), neg(q), q);
}
Value Lower::rsqrt(Value x) {
  Value prefix = prefixOr(x);
  Value z, normalization, correction;
  if (auto *cap = fixed(x) ? profile.find("ring.rsqrt_factors", prefix) : nullptr) {
    // Both factors depend solely on the prefix. Convert the packed rows with
    // a single B2A before either is consumed by an arithmetic multiplication.
    auto shape = tensor(x).getShape();
    auto n = tensor(x).getNumElements();
    auto packed = invoke(*cap, prefix, {Tensor::get({2, n}, b.getI64Type())},
                         b.getDictionaryAttr({})).front();
    auto arithmetic = share(packed, 'A');
    normalization = reshape(section(arithmetic, 0, 0, 1), shape);
    correction = reshape(section(arithmetic, 0, 1, 2), shape);
  } else {
    z = shl(bits("xor", prefix, shr(prefix, 1), dtype(x)), 1);
    normalization = reverseLow(z, 36, dtype(x));
  }
  Value u = fmul(x, normalization);
  Value p = add(
      polynomial(u, {0, -15.47994394, 38.4714796, -49.86605845, 26.02942339},
                 true),
      literal(x, 4.14285016f));
  if (correction)
    return trunc(mul(p, correction, b.getI64Type()), dtype(x));

  Value shuffled = z;
  for (int gap = 1; gap <= 16; gap *= 2) {
    uint64_t move = 0;
    for (int j = gap; j < 64; j += 4 * gap)
      move |= ((uint64_t{1} << gap) - 1) << j;
    Value m = raw(x, move);
    Value stay =
        bits("and", shuffled, raw(x, ~(move | (move << gap))), dtype(x));
    Value right = bits("and", shr(shuffled, gap), m, dtype(x));
    Value left = shl(bits("and", shuffled, m, dtype(x)), gap);
    shuffled = bits("xor", bits("xor", stay, right, dtype(x)), left, dtype(x));
  }
  Value mask = raw(x, 0xffffffff), even = bits("and", shuffled, mask, dtype(x));
  Value odd = bits("and", shr(shuffled, 32), mask, dtype(x)), parity = even;
  for (int n = 16; n; n /= 2)
    parity = bits("xor", parity, shr(parity, n), dtype(x));
  parity = bits("and", parity, raw(x, 1), b.getI1Type());
  Value reverse =
      reverseLow(bits("xor", odd, even, dtype(x)), 18, b.getI64Type());
  Value comp = mul(select(parity, raw(x, 724), raw(x, 512)), reverse);
  return trunc(mul(p, comp, b.getI64Type()), dtype(x));
}
Value Lower::sqrtFixed(Value x) {
  Value y = rsqrt(x), g = fmul(x, y), h = fmul(y, literal(x, .5));
  return fmul(g, sub(literal(x, 1.5), fmul(g, h)));
}
Value Lower::trig(Value x, StringRef name) {
  SmallVector<double> coeff;
  if (name == "tanh") {
    x = select(less(x, literal(x, -5)), literal(x, -5), x);
    x = select(less(literal(x, 5), x), literal(x, 5), x);
    x = fmul(x, literal(x, .2));
    coeff = {1.2514045938932097,  -.3655987797163166,   .17253141478140663,
             -.08943445792774211, .047703017901250824,  -.025830290571688078,
             .014338801903468182, -.008541730970059077, .0061230685785789475};
  } else {
    if (rep(x) == 'P')
      return publicMath(name, x);
    if (name == "cosine")
      x = sub(literal(x, M_PI / 2), x);
    Value turns =
        floorFixed(fmul(add(x, literal(x, M_PI)), literal(x, 1 / (2 * M_PI))));
    x = fmul(sub(x, fmul(turns, literal(x, 2 * M_PI))),
             literal(x, .25464790894703254));
    coeff = {-.07570787578233389, -.8532364056408055, .2474789050491474,
             -.02719844932262742, .0016750058127101841};
  }
  Value y = sub(mul(square(x), raw(x, 4)), literal(x, 2));
  Value prev = x, term = fmul(x, sub(y, literal(x, 1)));
  Value acc = mul(x, literal(x, float(coeff[0])), b.getI64Type());
  for (size_t i = 1; i < coeff.size(); ++i) {
    acc = add(acc, mul(term, literal(x, float(coeff[i])), b.getI64Type()));
    if (i + 1 < coeff.size()) {
      Value next = sub(fmul(y, term), prev);
      prev = term;
      term = next;
    }
  }
  return trunc(acc, dtype(x));
}
Value Lower::acosFixed(Value x) {
  if (rep(x) == 'P')
    return publicMath("acos", x);
  Value sign = msb(x), ax = select(sign, neg(x), x);
  Value p = polynomial(ax, {1.5707288, -.2121144, .0742610, -.0187293});
  Value theta = fmul(sqrtFixed(sub(literal(x, 1), ax)), p, true);
  return select(sign, sub(literal(x, M_PI), theta), theta);
}
Value Lower::power(Value x, Value y) {
  if (!fixed(x)) {
    Value r = literal(x, 1), base = x;
    for (int i = 0; i < 6; ++i) {
      Value bit = bits("and", shr(y, i), raw(y, 1), b.getI1Type());
      r = mul(r, select(bit, base, literal(x, 1)));
      if (i < 5)
        base = mul(base, base);
    }
    Value unit = equal(select(msb(x), neg(x), x), literal(x, 1));
    return select(bits("and", msb(y), invert(unit), b.getI1Type()),
                  literal(x, 0), r);
  }
  if (rep(x) == 'P' && rep(y) == 'P')
    return publicMath("pow", {x, y});
  Value negative = msb(x), ax = select(negative, neg(x), x);
  Value log = logarithm(share(ax, 'A'));
  Value exponent = fmul(product(log, y, dtype(x)), literal(x, 1.442695f));
  Value integer = shr(exponent, 18), frac = sub(exponent, shl(integer, 18));
  Value p = frac,
        acc = mul(frac, literal(x, .693147180426163f), b.getI64Type());
  for (double c : {.240226510710170, .555040686204663f / 10.,
                   .961834122588046f / 100., .133273035928143f / 100.}) {
    p = fmul(frac, p);
    acc = add(acc, mul(p, literal(x, float(c)), b.getI64Type()));
  }
  Value r = add(trunc(acc, dtype(x)), literal(x, .100000007744302f * 10));
  for (int i = 0; i < 5; ++i) {
    Value bit = bits("and", shr(integer, i), raw(x, 1), b.getI1Type());
    r = mul(r, select(bit, raw(x, int64_t{1} << (1 << i)), raw(x, 1)));
  }
  r = select(msb(exponent), trunc(r, dtype(x), 32), r);
  Value odd = bits("and", shr(y, 18), raw(y, 1), b.getI1Type());
  return select(bits("and", negative, odd, b.getI1Type()), neg(r), r);
}
Values Lower::nonlinear(Operation &s, Values args, Tensor t) {
  StringRef name = s.getName().stripDialect();
  if (args.empty())
    error("no lowering for " + s.getName().getStringRef());
  Value x = args[0], y = args.size() > 1 ? args[1] : Value();
  Type dt = t.getElementType();
  if (name == "abs")
    return {select(msb(x), neg(x), x)};
  if (name == "sign") {
    Value sign = select(msb(x), literal(x, -1), literal(x, 1));
    auto ignore = s.getAttrOfType<BoolAttr>("ignore_zero");
    return {ignore && ignore.getValue()
                ? sign
                : select(equal(x, literal(x, 0)), literal(x, 0), sign)};
  }
  if (name == "floor")
    return {floorFixed(x)};
  if (name == "ceil")
    return {floorFixed(add(x, raw(x, (1 << 18) - 1)))};
  if (name == "divide")
    return {divide(x, y)};
  if (name == "remainder") {
    // Remainder converts its quotient to an integer; even a small change in
    // the division approximation can cross that integer boundary.
    Value q = fixed(x) ? reciprocal(y, x) : divide(x, y);
    if (fixed(x))
      q = dtypeCast(dtypeCast(q, b.getI64Type()), dt);
    return {sub(x, product(q, y, dt))};
  }
  if (name == "popcnt")
    return {popcount(x, cast<IntegerType>(dt).getWidth(), dt)};
  if (name == "round_nearest_afz") {
    Value bias = select(msb(x), literal(x, -.5), literal(x, .5));
    return {dtypeCast(dtypeCast(add(x, bias), b.getI64Type()), dt)};
  }
  if (name == "round_nearest_even") {
    Value base = floorFixed(x), frac = sub(x, base), half = literal(x, .5);
    Value odd = bits("and", shr(base, 18), raw(x, 1), b.getI1Type());
    Value up = bitOr(less(half, frac),
                     bits("and", odd, equal(frac, half), b.getI1Type()));
    return {add(base, dtypeCast(up, dt))};
  }
  if (name == "exponential")
    return {exponential(x)};
  if (name == "exponential_minus_one")
    return {sub(exponential(x), literal(x, 1))};
  if (name == "log")
    return {logarithm(x)};
  if (name == "log_plus_one")
    return {logarithm(add(x, literal(x, 1)))};
  if (name == "logistic")
    return {reciprocal(add(literal(x, 1), exponential(neg(x))))};
  if (name == "tanh" || name == "cosine" || name == "sine")
    return {trig(x, name)};
  if (name == "reciprocal")
    return {reciprocal(x)};
  if (name == "rsqrt")
    return {rsqrt(x)};
  if (name == "sqrt")
    return {sqrtFixed(x)};
  if (name == "acos")
    return {acosFixed(x)};
  if (name == "asin")
    return {rep(x) == 'P' ? publicMath("asin", x)
                          : sub(literal(x, M_PI / 2), acosFixed(x))};
  if (name == "power")
    return {power(x, y)};
  if (name == "atan2") {
    if (rep(x) == 'P' && rep(y) == 'P')
      return {publicMath("atan2", args)};
    Value sx = msb(y), sy = msb(x), ax = select(sx, neg(y), y),
          ay = select(sy, neg(x), x);
    Value swap = less(ax, ay), hi = select(swap, ay, ax);
    Value ratio = reciprocal(hi, sub(add(ax, ay), hi), true);
    Value theta = polynomial(ratio,
                             {.0000063893490851163976, .99938232039482577,
                              .0096717091887422429, -.38851091678439126,
                              .13850820695354954, .065822467870128534,
                              -.039488402923576769},
                             true);
    theta = select(swap, sub(literal(x, M_PI / 2), theta), theta);
    theta = select(sx, sub(literal(x, M_PI), theta), theta);
    return {select(sy, neg(theta), theta)};
  }
  if (name.starts_with("shift_")) {
    StringRef op = name == "shift_left"            ? "ring.lshift"
                   : name == "shift_right_logical" ? "ring.rshift"
                                                   : "ring.arshift";
    if (rep(y) == 'P')
      return {shift(op, x, y, dt)};
    Value result = literal(x, 0);
    for (unsigned i = 0; i < cast<IntegerType>(dt).getWidth(); ++i)
      result = add(result, mul(shift(op, x, raw(x, i), dt),
                               equal(y, literal(y, i)), dt));
    return {result};
  }
  error("no lowering for " + s.getName().getStringRef());
}
} // namespace gpu_mpc::lowering
