#pragma once
#include "src/pphlo_to_hal/native/Dialect.h"
#include "src/pphlo_to_hal/native/Lower.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "libspu/dialect/pphlo/IR/types.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;
namespace gpu_mpc {
namespace lowering {
using Shape = SmallVector<int64_t>;
using Values = SmallVector<Value>;
using Tensor = RankedTensorType;
struct Attrs : NamedAttrList {
  using NamedAttrList::NamedAttrList;
  Attrs(std::initializer_list<NamedAttribute> list)
      : NamedAttrList(ArrayRef<NamedAttribute>(list)) {}
};

inline Tensor tensor(Value v) { return cast<Tensor>(v.getType()); }
inline Type dtype(Value v) { return tensor(v).getElementType(); }
inline bool fixed(Value v) { return isa<FloatType>(dtype(v)); }
inline char rep(Value v) { return representation(v.getType()); }
inline Tensor convertType(Type type) {
  auto t = dyn_cast<Tensor>(type);
  if (!t || !t.hasStaticShape())
    throw std::runtime_error("expected static ranked PPHLO tensor: " +
                             spelling(type));
  if (auto secret = dyn_cast<spu::pphlo::SecretType>(t.getElementType())) {
    Type base = secret.getBaseType();
    return withRep(Tensor::get(t.getShape(), base),
                   base.isInteger(1) ? 'B' : 'A');
  }
  return t;
}

// Compile a function into a fresh SSA body. The source and destination coexist
// until every source return has been mapped, including region captures.
class Lower {
public:
  Lower(OpBuilder &builder, const Protocol &protocol, Location location)
      : b(builder), profile(protocol), loc(location) {}
  OpBuilder &b;
  const Protocol &profile;
  Location loc;
  DenseMap<std::pair<Value, char>, SmallVector<Value, 2>> conversions;

  [[noreturn]] void error(const Twine &text) {
    emitError(loc, text);
    throw std::runtime_error("PPHLO lowering failed");
  }
  Operation *op(StringRef name, ValueRange args, TypeRange types,
                const Attrs &attrs = {}, unsigned regions = 0) {
    OperationState state(loc, ("hal." + name).str());
    state.addOperands(args);
    state.addTypes(types);
    state.addAttributes(attrs);
    for (unsigned i = 0; i < regions; ++i)
      state.addRegion();
    return b.create(state);
  }
  Value one(StringRef name, ValueRange args, Tensor out,
            const Attrs &attrs = {}) {
    // SPU stores complex tensors in separate real and imaginary arrays.
    if (auto complex = dyn_cast<ComplexType>(out.getElementType());
        complex &&
        llvm::is_contained(ArrayRef<StringRef>{"reshape", "transpose", "slice",
                                               "broadcast_to", "reverse", "pad",
                                               "concatenate", "a2b", "b2a",
                                               "p2a", "a2p"},
                           name)) {
      Values parts;
      for (StringRef component : {"real", "imag"}) {
        Values inputs;
        for (Value v : args) {
          auto c = dyn_cast<ComplexType>(dtype(v));
          inputs.push_back(c ? one(component, v,
                                   withRep(like(v, c.getElementType()), rep(v)))
                             : v);
        }
        parts.push_back(
            one(name, inputs,
                Tensor::get(out.getShape(), complex.getElementType(),
                            out.getEncoding()),
                attrs));
      }
      return one("complex", parts, out);
    }
    return op(name, args, TypeRange{out}, attrs)->getResult(0);
  }
  Tensor like(Value x, Type element) {
    return Tensor::get(tensor(x).getShape(), element);
  }
  Value literal(Tensor t, double value) {
    t = withRep(t, 'P');
    Type el = t.getElementType();
    if (auto c = dyn_cast<ComplexType>(el)) {
      auto component = Tensor::get(t.getShape(), c.getElementType());
      return one("complex", {literal(component, value), literal(component, 0)},
                 t);
    }
    Attribute elem;
    if (isa<FloatType>(el))
      elem = b.getFloatAttr(el, value);
    else
      elem = b.getIntegerAttr(el, static_cast<int64_t>(value));
    return one("constant", {}, t,
               {b.getNamedAttr("value", DenseElementsAttr::get(t, elem))});
  }
  Value raw(Value x, int64_t n) {
    Tensor t = like(x, b.getI64Type());
    return one("constant", {}, t,
               {b.getNamedAttr("value", DenseElementsAttr::get(
                                            t, b.getI64IntegerAttr(n)))});
  }
  Value share(Value x, char target) {
    char src = rep(x);
    if (src == target)
      return x;
    auto key = std::make_pair(x, target);
    // Reuse only dominating materializations. A conversion in a sibling
    // branch must never escape its block.
    for (Value cached : llvm::reverse(conversions[key])) {
      for (Block *scope = b.getInsertionBlock(); scope;
           scope = scope->getParentOp()->getBlock())
        if (scope == cached.getParentBlock())
          return cached;
    }
    if (src == 'P' && target == 'B')
      return share(share(x, 'A'), 'B');
    if (src == 'B' && target == 'P')
      return share(share(x, 'A'), 'P');
    StringRef name = target == 'P'   ? "a2p"
                     : src == 'P'    ? "p2a"
                     : target == 'A' ? "b2a"
                                     : "a2b";
    Value converted = one(name, x, withRep(tensor(x), target));
    conversions[key].push_back(converted);
    return converted;
  }
  Values invoke(const Capability &c, ValueRange args, ArrayRef<Tensor> outs,
                DictionaryAttr attrs, Operation **call = nullptr,
                unsigned regions = 0) {
    if (outs.size() != c.outputs.size())
      error("kernel result arity mismatch: " + c.kernel);
    SmallVector<Type> types;
    for (size_t i = 0; i < outs.size(); ++i)
      types.push_back(withRep(outs[i], c.outputs[i]));
    Attrs a(attrs);
    if (!c.standard) {
      a = Attrs();
      a.set("kernel", b.getStringAttr(c.kernel));
      a.set("semantic", b.getStringAttr(c.semantic));
      a.set("signature", b.getStringAttr(c.inputs + "->" + c.outputs));
      a.set("source_attrs", attrs);
    }
    auto *created =
        op(c.standard ? c.kernel : "protocol_call", args, types, a, regions);
    if (call)
      *call = created;
    return Values(created->getResults());
  }
  Value ring(StringRef semantic, ValueRange operands, Tensor out,
             StringRef fallback, const Attrs &attrs = {},
             bool commutative = false) {
    Values args(operands);
    auto dict = attrs.getDictionary(b.getContext());
    if (llvm::all_of(args, [](Value v) { return rep(v) == 'P'; })) {
      Attrs a(attrs);
      a.set("semantic", b.getStringAttr(semantic));
      return one("public", args, withRep(out, 'P'), a);
    }
    auto *cap = profile.find(semantic, args, dict);
    if (!cap && commutative && args.size() == 2) {
      std::swap(args[0], args[1]);
      cap = profile.find(semantic, args, dict);
      if (!cap)
        std::swap(args[0], args[1]);
    }
    if (!cap) {
      cap = profile.named(fallback);
      if (!cap || cap->inputs.size() != args.size())
        error("missing primitive " + fallback);
      for (size_t i = 0; i < args.size(); ++i) {
        if (cap->inputs[i] == 'P' && rep(args[i]) != 'P')
          error("primitive requires public operand");
        args[i] = share(args[i], cap->inputs[i]);
      }
    }
    return invoke(*cap, args, {out}, dict).front();
  }
  Value add(Value x, Value y, Type dt = {}) {
    if (!dt)
      dt = dtype(x);
    return ring("ring.add", {x, y}, like(x, dt), "add_aa", {}, true);
  }
  Value mul(Value x, Value y, Type dt = {}) {
    if (!dt)
      dt = dtype(x);
    return ring("ring.mul", {x, y}, like(x, dt), "mul_aa", {}, true);
  }
  Value bits(StringRef kind, Value x, Value y, Type dt) {
    bool isAnd = kind == "and";
    return ring(isAnd ? "ring.and" : "ring.xor", {x, y}, like(x, dt),
                isAnd ? "and_bb" : "xor_bb", {}, true);
  }
  Value shift(StringRef semantic, Value x, Value count, Type dt) {
    StringRef kernel = semantic == "ring.lshift"   ? "lshift_b"
                       : semantic == "ring.rshift" ? "rshift_b"
                                                   : "arshift_b";
    return ring(semantic, {x, count}, like(x, dt), kernel);
  }
  Value neg(Value x) { return mul(x, raw(x, -1), dtype(x)); }
  Value sub(Value x, Value y) { return add(x, neg(y), dtype(x)); }
  Value msb(Value x) {
    auto t = like(x, b.getI1Type());
    if (auto *c = profile.find("ring.msb", x))
      return invoke(*c, x, {t}, b.getDictionaryAttr({})).front();
    return shift("ring.rshift", x, raw(x, 63), b.getI1Type());
  }
  Value less(Value x, Value y) { return msb(sub(x, y)); }
  Value invert(Value x) {
    return bits("xor", x, raw(x, dtype(x).isInteger(1) ? 1 : -1), dtype(x));
  }
  Value equal(Value x, Value y) {
    auto t = like(x, b.getI1Type());
    if (auto *c = profile.find("ring.equal", {x, y}))
      return invoke(*c, {x, y}, {t}, b.getDictionaryAttr({})).front();
    // The sign bit of v | -v is 1 for every nonzero FM64 value.
    Value v = bits("xor", x, y, b.getI64Type());
    Value n = neg(v);
    return invert(msb(bitOr(v, n)));
  }
  Value bitOr(Value x, Value y) {
    return bits("xor", bits("xor", x, y, dtype(x)), bits("and", x, y, dtype(x)),
                dtype(x));
  }
  Value trunc(Value x, Type dt, int64_t n = 18, bool positive = false) {
    return ring("ring.trunc", x, like(x, dt), "trunc_a",
                {b.getNamedAttr("bits", b.getI64IntegerAttr(n)),
                 b.getNamedAttr("positive", b.getBoolAttr(positive))});
  }
  Value product(Value x, Value y, Type dt) {
    if (fixed(x) && fixed(y))
      return trunc(mul(x, y, b.getI64Type()), dt);
    return mul(x, y, dt);
  }
  Value select(Value p, Value x, Value y) {
    if (tensor(p).getShape() != tensor(x).getShape())
      p = broadcast(p, tensor(x).getShape(), {});
    if (auto complex = dyn_cast<ComplexType>(dtype(x))) {
      Values parts;
      auto element = complex.getElementType();
      for (StringRef component : {"real", "imag"}) {
        Value a = one(component, x, withRep(like(x, element), rep(x)));
        Value b = one(component, y, withRep(like(y, element), rep(y)));
        parts.push_back(select(p, a, b));
      }
      return one("complex", parts, withRep(tensor(x), rep(parts.front())));
    }
    return add(y, mul(p, sub(x, y), dtype(x)), dtype(x));
  }
  Value dtypeCast(Value x, Type dst) {
    if (dtype(x) == dst)
      return x;
    if (fixed(x) == isa<FloatType>(dst))
      return one("bitcast", x, withRep(like(x, dst), rep(x)));
    if (!fixed(x))
      return shift("ring.lshift", x, raw(x, 18), dst);
    Value corrected =
        add(x, mul(raw(x, (1 << 18) - 1), msb(x), b.getI64Type()), dtype(x));
    return shift("ring.arshift", corrected, raw(x, 18), dst);
  }
  Value reshape(Value x, ArrayRef<int64_t> shape) {
    if (tensor(x).getShape() == shape)
      return x;
    return one("reshape", x, withRep(Tensor::get(shape, dtype(x)), rep(x)));
  }
  Value broadcast(Value x, ArrayRef<int64_t> shape, ArrayRef<int64_t> dims) {
    return one(
        "broadcast_to", x, withRep(Tensor::get(shape, dtype(x)), rep(x)),
        {b.getNamedAttr("broadcast_dimensions", b.getDenseI64ArrayAttr(dims))});
  }
  Value slice(Value x, ArrayRef<int64_t> start, ArrayRef<int64_t> end,
              ArrayRef<int64_t> step) {
    Shape shape;
    for (size_t i = 0; i < start.size(); ++i)
      shape.push_back((end[i] - start[i] + step[i] - 1) / step[i]);
    return one("slice", x, withRep(Tensor::get(shape, dtype(x)), rep(x)),
               {b.getNamedAttr("start_indices", b.getDenseI64ArrayAttr(start)),
                b.getNamedAttr("limit_indices", b.getDenseI64ArrayAttr(end)),
                b.getNamedAttr("strides", b.getDenseI64ArrayAttr(step))});
  }
  Value section(Value x, int axis, int64_t low, int64_t high,
                int64_t stride = 1) {
    Shape end(tensor(x).getShape()), start(end.size(), 0), steps(end.size(), 1);
    end[axis] = high;
    start[axis] = low;
    steps[axis] = stride;
    return slice(x, start, end, steps);
  }
  Value matrix(Value x, Value y, Tensor out) {
    Shape a(tensor(x).getShape()), z(tensor(y).getShape());
    if (a.empty() || z.empty() || a.size() > 2 || z.size() > 2 ||
        a.back() != z.front())
      error("unsupported dot shape");
    int64_t m = a.size() == 2 ? a.front() : 1, k = a.back(),
            n = z.size() == 2 ? z.back() : 1;
    bool fx = fixed(x) && fixed(y);
    Type dt = fx ? b.getI64Type() : out.getElementType();
    Tensor t = Tensor::get({m, n}, dt);
    x = reshape(x, {m, k});
    y = reshape(y, {k, n});
    Value result;
    auto *kernel = profile.find("ring.mmul", {x, y});
    if (!kernel && (rep(x) != 'P' || rep(y) != 'P')) {
      // A binary selector times an arithmetic embedding table is still one
      // matrix product. Convert each operand once, before contracting K.
      kernel = profile.find("ring.mmul", {x, y}, {}, {}, "AA");
      if (kernel) {
        x = share(x, 'A');
        y = share(y, 'A');
      }
    }
    if (kernel)
      result = invoke(*kernel, {x, y}, {t}, b.getDictionaryAttr({})).front();
    else {
      // Accumulate raw products, then restore the scale once per matrix
      // element.
      for (int64_t j = 0; j < k; ++j) {
        Value lhs =
            broadcast(reshape(section(x, 1, j, j + 1), {m}), {m, n}, {0});
        Value rhs =
            broadcast(reshape(section(y, 0, j, j + 1), {n}), {m, n}, {1});
        Value term = mul(lhs, rhs, dt);
        result = result ? add(result, term, dt) : term;
      }
      if (!result)
        result = share(literal(t, 0), representation(out));
    }
    if (fx)
      result = trunc(result, out.getElementType());
    return reshape(result, out.getShape());
  }

  Value cat(ValueRange values, int64_t axis) {
    if (values.empty())
      error("cannot concatenate an empty list");
    if (values.size() == 1)
      return values.front();
    Shape shape(tensor(values.front()).getShape());
    shape[axis] = 0;
    Values inputs(values);
    char r = rep(inputs.front());
    for (Value v : inputs) {
      shape[axis] += tensor(v).getDimSize(axis);
      if (rep(v) != r)
        r = 'A';
    }
    for (Value &v : inputs)
      v = share(v, r);
    return one("concatenate", inputs,
               withRep(Tensor::get(shape, dtype(inputs.front())), r),
               {b.getNamedAttr("dimension", b.getI64IntegerAttr(axis))});
  }
  Value transpose(Value x, ArrayRef<int64_t> perm) {
    Shape shape;
    for (int64_t d : perm)
      shape.push_back(tensor(x).getDimSize(d));
    return one("transpose", x, withRep(Tensor::get(shape, dtype(x)), rep(x)),
               {b.getNamedAttr("permutation", b.getDenseI64ArrayAttr(perm))});
  }
  Value iota(ArrayRef<int64_t> shape, Type dt, int axis);
  Values sort(Operation &s, Values args, ArrayRef<Tensor> outs, IRMapping &env,
              DictionaryAttr topK = {});
  Values window(Operation &s, Values args, ArrayRef<Tensor> outs,
                IRMapping &env);
  Value updateSlice(Value base, Value update, ValueRange indices);
  Value gather(Value base, Value indices, Tensor out, DictionaryAttr attrs);
  Values control(Operation &s, Values args, ArrayRef<Tensor> outs,
                 IRMapping &env);
  Values reduce(Operation &s, Values args, ArrayRef<Tensor> outs,
                IRMapping &env);
  Values layout(Operation &s, Values args, ArrayRef<Tensor> outs);
  Value literal(Value x, double n) { return literal(tensor(x), n); }
  Value shr(Value x, int n, Type dt = {}) {
    return shift("ring.rshift", x, raw(x, n), dt ? dt : dtype(x));
  }
  Value shl(Value x, int n, Type dt = {}) {
    return shift("ring.lshift", x, raw(x, n), dt ? dt : dtype(x));
  }
  Value floorFixed(Value x) {
    return shl(shift("ring.arshift", x, raw(x, 18), dtype(x)), 18);
  }
  Value fmul(Value x, Value y, bool positive = false) {
    return trunc(mul(x, y, b.getI64Type()), dtype(x), 18, positive);
  }
  Value square(Value x) { return fmul(x, x, true); }
  Value prefixOr(Value x);
  Value reverseLow(Value x, int width, Type dt);
  Value popcount(Value x, int width, Type dt);
  Value polynomial(Value x, ArrayRef<double> coeff, bool positive = false);
  Value exponential(Value x);
  Value logarithm(Value x);
  Value divide(Value x, Value y);
  Value reciprocal(Value denominator, Value numerator = {},
                   bool positive = false);
  Value rsqrt(Value x);
  Value sqrtFixed(Value x);
  Value composite(Operation &source, StringRef semantic, ValueRange args,
                  ArrayRef<Tensor> outs);
  Value trig(Value x, StringRef name);
  Value acosFixed(Value x);
  Value power(Value x, Value y);
  Value publicMath(StringRef name, ValueRange args);
  Values nonlinear(Operation &s, Values args, Tensor t);
  Value dynamicSlice(Value base, ValueRange indices, Tensor out);
  Value clipIndex(Value x, int64_t limit);
  Values block(Block &src, ValueRange args, IRMapping env,
               ArrayRef<int64_t> batch = {}) {
    env.map(src.getArguments(), args);
    for (Operation &source : src) {
      loc = source.getLoc();
      Values inputs;
      for (Value v : source.getOperands())
        inputs.push_back(env.lookup(v));
      if (source.hasTrait<OpTrait::IsTerminator>()) {
        if (source.getName().getStringRef() != "func.return" &&
            source.getName().getStringRef() != "pphlo.return")
          error("unknown region terminator");
        return inputs;
      }
      SmallVector<Tensor> outs;
      for (Type type : source.getResultTypes()) {
        Tensor t = convertType(type);
        Shape shape(batch);
        llvm::append_range(shape, t.getShape());
        outs.push_back(Tensor::get(shape, t.getElementType(), t.getEncoding()));
      }
      Values results = lower(source, inputs, outs, env, batch);
      if (results.size() != outs.size())
        error("result arity mismatch");
      for (auto [v, t] : llvm::zip(results, outs))
        if (tensor(v).getShape() != t.getShape() ||
            dtype(v) != t.getElementType() ||
            ((rep(v) == 'P') != (representation(t) == 'P')))
          error("result type mismatch for " + source.getName().getStringRef());
      env.map(source.getResults(), results);
    }
    error("expected region terminator");
  }
  Values lower(Operation &source, Values args, ArrayRef<Tensor> outs,
               IRMapping &env, ArrayRef<int64_t> batch);
};

} // namespace lowering
} // namespace gpu_mpc
