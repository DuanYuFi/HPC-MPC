#include "src/protocols/aby3/Lower.h"

#include "src/protocols/aby3/Encode.h"
#include "src/protocols/aby3/Gelu.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "llvm/ADT/StringSwitch.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace gpu_mpc::aby3 {
namespace {

Shape shapeOf(mlir::Value value) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  if (!type || !type.hasStaticShape() || size_t(type.getRank()) > Layout::maxRank)
    throw std::runtime_error("expected static tensor of rank at most eight");
  Shape shape;
  shape.dims.assign(type.getShape().begin(), type.getShape().end());
  shape.bytes();
  return shape;
}

Layout layoutOf(mlir::Operation &op, const Shape &out) {
  Layout map;
  auto name = op.getName().stripDialect();
  if (name == "reshape" || name == "bitcast") return map;
  auto in = shapeOf(op.getOperand(0));
  size_t strides[Layout::maxRank]{}, stride = 1;
  for (size_t i = in.dims.size(); i-- > 0;) {
    strides[i] = stride;
    stride *= in.dims[i];
  }
  map.rank = out.dims.size();
  std::copy(out.dims.begin(), out.dims.end(), map.dimensions);
  auto attr = [&](llvm::StringRef key) {
    return op.getAttrOfType<mlir::DenseI64ArrayAttr>(key).asArrayRef();
  };
  if (name == "transpose") {
    auto axes = attr("permutation");
    for (size_t i = 0; i < axes.size(); ++i) map.strides[i] = strides[axes[i]];
  } else if (name == "broadcast_to") {
    auto axes = attr("broadcast_dimensions");
    for (size_t i = 0; i < in.dims.size(); ++i) {
      size_t axis = axes.empty() ? out.dims.size() - in.dims.size() + i : size_t(axes[i]);
      if (in.dims[i] != 1) map.strides[axis] = strides[i];
    }
  } else {
    auto starts = attr("start_indices"), steps = attr("strides");
    for (size_t i = 0; i < map.rank; ++i) {
      map.offset += starts[i] * strides[i];
      map.strides[i] = steps[i] * strides[i];
    }
  }
  return map;
}

Literal constant(mlir::Operation &op) {
  auto attr = op.getAttrOfType<mlir::DenseElementsAttr>("value");
  Literal result;
  size_t count = attr.isSplat() ? 1 : attr.getNumElements();
  if (mlir::isa<mlir::FloatType>(attr.getElementType())) {
    auto it = attr.getValues<llvm::APFloat>().begin();
    for (size_t i = 0; i < count; ++i, ++it)
      result.words.push_back(encodeFloat((*it).convertToDouble()));
  } else {
    auto it = attr.getValues<llvm::APInt>().begin();
    for (size_t i = 0; i < count; ++i, ++it)
      result.words.push_back(attr.getElementType().isInteger(1) ?
                             (*it).getZExtValue() : (*it).getSExtValue());
  }
  return result;
}

class Builder {
 public:
  ProtocolGraph build(mlir::func::FuncOp main,
                      const std::optional<std::vector<unsigned>> &owners) {
    if (!main || !main.getBody().hasOneBlock())
      throw std::runtime_error("expected a single-block @main");
    if (owners && owners->size() != main.getNumArguments())
      throw std::invalid_argument("wrong number of argument owners");
    llvm::DenseMap<mlir::Value, Replicated> values;
    for (auto arg : main.getArguments()) {
      Shape shape = shapeOf(arg);
      char rep = representation(arg.getType());
      if (rep != 'A' && rep != 'B') throw std::runtime_error("expected private argument");
      graph_.arguments.push_back(shape);
      auto &shares = values[arg];
      bool external = main->getParentOp()->hasAttr("gpu_mpc.external_inputs");
      if (external && rep != 'A')
        throw std::runtime_error("external inputs require arithmetic shares");
      if (owners && !external) {
        unsigned p = owners->at(arg.getArgNumber());
        if (p >= 3) throw std::runtime_error("invalid private argument owner");
        shares = split(p, node(p, shape, PrivateInput{arg.getArgNumber()}), rep == 'B');
        continue;
      }
      for (unsigned p = 0; p < 3; ++p)
        for (size_t slot = 0; slot < 2; ++slot)
          shares[p][slot] = node(p, shape, Input{arg.getArgNumber(), slot});
    }
    for (auto &op : main.front()) {
      if (mlir::isa<mlir::func::ReturnOp>(op)) {
        for (auto operand : op.getOperands()) {
          const auto &shares = values.at(operand);
          if (!owners) {
            graph_.outputs.push_back(shares);
          } else {
            char rep = representation(operand.getType());
            if (rep == 'P') throw std::runtime_error("expected private result");
            Binary sum = rep == 'B' ? Binary::Xor : Binary::Add;
            auto missing = send(shares[2][1], 1);
            graph_.privateOutputs.push_back(bin(sum, bin(sum, shares[1][0], shares[1][1]), missing));
          }
        }
        continue;
      }
      auto begin = graph_.nodes.size();
      auto name = op.getName().getStringRef();
      if (op.getNumResults() != 1)
        throw std::runtime_error("expected single-result ABY3 instruction: " + name.str());
      auto out = shapeOf(op.getResult(0));
      auto arg = [&](size_t i) -> const Replicated & { return values.at(op.getOperand(i)); };
      Replicated shares{};
      if (name == "hal.one_hot_a") {
        shares = arithmeticOneHot(arg(0), out);
      } else if (name == "hal.matmul_aa") {
        shares = multiply(arg(0), arg(1), out);
      } else if (name == "hal.equal_aa") {
        shares = equal(arg(0), arg(1), out);
      } else if (name == "hal.mul_aa") {
        shares = multiply(arg(0), arg(1), out, Binary::Mul);
      } else if (name == "hal.b2a") {
        shares = provenBit(op.getOperand(0))
                     ? inject(0, node(0, out, Literal{{1}}), arg(0))
                     : booleanToArithmetic(arg(0), out);
      } else if (name == "hal.a2b") {
        shares = arithmeticToBoolean(arg(0), out);
      } else if (name == "hal.and_bb") {
        shares = multiply(arg(0), arg(1), out, Binary::And);
      } else if (name == "hal.rsqrt_factors_b") {
        shares = slots([&](unsigned p, size_t s) {
          return node(p, out, RsqrtFactors{}, {arg(0)[p][s]});
        });
      } else if (name == "hal.xor_bb" || name == "hal.xor_bp") {
        // XORing a public word into all three components contributes it once.
        shares = combine(Binary::Xor, arg(0), arg(1));
      } else if (name == "hal.and_bp") {
        shares = combine(Binary::And, arg(0), arg(1));
      } else if (name == "hal.lshift_b" || name == "hal.rshift_b") {
        shares = combine(name == "hal.lshift_b" ? Binary::Left : Binary::Right,
                         arg(0), arg(1));
      } else if (name == "hal.round_div_pp") {
        for (unsigned p = 0; p < 3; ++p)
          shares[p].fill(bin(Binary::RoundedDiv, arg(0)[p][0], arg(1)[p][0]));
      } else if (name == "hal.public") {
        auto semantic = op.getAttrOfType<mlir::StringAttr>("semantic").getValue();
        for (unsigned p = 0; p < 3; ++p) {
          NodeId value;
          if (semantic == "ring.trunc") {
            auto bits = op.getAttrOfType<mlir::IntegerAttr>("bits").getInt();
            value = node(p, out, Shift{unsigned(bits)}, {arg(0)[p][0]});
          } else {
            auto kind = llvm::StringSwitch<std::optional<Binary>>(semantic)
                .Case("ring.add", Binary::Add).Case("ring.mul", Binary::Mul)
                .Case("ring.and", Binary::And).Case("ring.xor", Binary::Xor)
                .Case("ring.lshift", Binary::Left).Case("ring.rshift", Binary::Right)
                .Default(std::nullopt);
            if (!kind) throw std::runtime_error("unsupported public operation " + semantic.str());
            value = bin(*kind, arg(0)[p][0], arg(1)[p][0]);
          }
          shares[p].fill(value);
        }
      } else if (name == "hal.concatenate") {
        auto axis = op.getAttrOfType<mlir::IntegerAttr>("dimension").getInt();
        auto shape = shapeOf(op.getOperand(0));
        size_t inner = 1;
        for (size_t i = axis + 1; i < shape.dims.size(); ++i) inner *= shape.dims[i];
        shares = arg(0);
        for (size_t i = 1; i < op.getNumOperands(); ++i) {
          auto left = shape.dims[axis] * inner;
          shape.dims[axis] += shapeOf(op.getOperand(i)).dims[axis];
          Join join{left, shape.dims[axis] * inner};
          shares = slots([&](unsigned p, size_t s) {
            return node(p, shape, join, {shares[p][s], arg(i)[p][s]});
          });
        }
      } else if (name == "hal.p2a") {
        shares = slots([&](unsigned p, size_t s) {
          return (p + s) % 3 == 0 ? arg(0)[p][s] : node(p, out, Literal{{0}});
        });
      } else if (name == "hal.mul_a1b") {
        const auto &x = arg(0);
        auto first = inject(0, bin(Binary::Add, x[0][0], x[0][1]), arg(1));
        auto last = inject(2, x[2][0], arg(1));
        shares = combine(Binary::Add, first, last);
      } else if (name == "hal.msb_a2b") {
        shares = shift(arithmeticToBoolean(arg(0), out), out, ShiftKind::Right, 63);
      } else if (name == "hal.trunc_a") {
        unsigned bits = op.getAttrOfType<mlir::IntegerAttr>("bits").getInt();
        shares = truncate(arg(0), out, bits);
      } else if (name == "hal.constant" || name == "hal.iota") {
        Literal literal;
        if (name == "hal.constant") literal = constant(op);
        else for (size_t i = 0; i < out.elements(); ++i) literal.words.push_back(i);
        for (unsigned p = 0; p < 3; ++p)
          shares[p].fill(node(p, out, literal));
      } else if (name == "hal.reshape" || name == "hal.transpose" ||
                 name == "hal.broadcast_to" || name == "hal.slice" || name == "hal.bitcast") {
        auto layout = layoutOf(op, out);
        shares = slots([&](unsigned p, size_t s) {
          return node(p, out, layout, {arg(0)[p][s]});
        });
      } else if (name == "hal.add_aa" || name == "hal.add_ap" || name == "hal.mul_ap") {
        shares = slots([&](unsigned p, size_t s) {
          if (name == "hal.add_ap" && (p + s) % 3 != 0) return arg(0)[p][s];
          return bin(name == "hal.mul_ap" ? Binary::Mul : Binary::Add,
                     arg(0)[p][s], arg(1)[p][s]);
        });
      } else {
        throw std::runtime_error("unsupported ABY3 instruction " + name.str());
      }
      values[op.getResult(0)] = shares;
      graph_.steps.push_back({name.str(), shares, begin, graph_.nodes.size()});
    }
    return std::move(graph_);
  }

 private:
  ProtocolGraph graph_;
  unsigned nextTruncParty_ = 0;

  NodeId node(unsigned party, Shape shape, Operation op, std::vector<NodeId> deps = {}) {
    graph_.nodes.push_back({party, std::move(shape), std::move(op), std::move(deps)});
    return graph_.nodes.size() - 1;
  }

  template<class F>
  Replicated slots(F make) {
    Replicated result;
    for (unsigned p = 0; p < 3; ++p)
      for (size_t s = 0; s < 2; ++s) result[p][s] = make(p, s);
    return result;
  }

  NodeId bin(Binary op, NodeId x, NodeId y) {
    const auto &a = graph_.nodes.at(x);
    const auto &b = graph_.nodes.at(y);
    if (a.party != b.party || a.shape.dims != b.shape.dims)
      throw std::logic_error("nonlocal or mismatched elementwise operands");
    return node(a.party, a.shape, op, {x, y});
  }

  NodeId send(NodeId src, unsigned to) {
    const auto &x = graph_.nodes.at(src);
    return node(to, x.shape, Transfer{x.party}, {src});
  }

  // SPU V2A with one split generated directly on both endpoints of its edge.
  Replicated split(unsigned owner, NodeId value, bool boolean) {
    auto shape = graph_.nodes.at(value).shape;
    auto prev = (owner + 2) % 3, next = (owner + 1) % 3;
    auto random = pairRandom(owner, prev, shape);
    auto other = bin(boolean ? Binary::Xor : Binary::Sub, value, random[0]);
    Replicated shares;
    shares[owner] = {random[0], other};
    shares[next] = {send(other, next), node(next, shape, Literal{{0}})};
    shares[prev] = {node(prev, shape, Literal{{0}}), random[1]};
    return shares;
  }

  // Both ends derive the same bytes separately, with distinct ranges for
  // every draw in a graph. The interpreter adds the per-invocation offset.
  std::array<NodeId, 2> pairRandom(unsigned a, unsigned b, Shape shape) {
    uint64_t start = graph_.randomBlocks;
    uint64_t blocks = (shape.elements() + 1) / 2;
    if (blocks > std::numeric_limits<uint64_t>::max() - start)
      throw std::overflow_error("pairwise PRG stream exhausted");
    graph_.randomBlocks += blocks;
    return {node(a, shape, PairRandom{b, start}), node(b, shape, PairRandom{a, start})};
  }

  Replicated multiply(const Replicated &x, const Replicated &y, Shape out, Binary productOp = Binary::Matmul) {
    std::array<std::array<NodeId, 2>, 3> masks;
    Replicated product;
    Binary sumOp = productOp == Binary::And ? Binary::Xor : Binary::Add;
    Binary maskOp = productOp == Binary::And ? Binary::Xor : Binary::Sub;
    for (unsigned p = 0; p < 3; ++p)
      masks[p] = pairRandom(p, (p + 1) % 3, out);
    for (unsigned p = 0; p < 3; ++p) {
      auto sum = node(p, graph_.nodes[y[p][0]].shape, sumOp, {y[p][0], y[p][1]});
      auto left = node(p, out, productOp, {x[p][0], sum});
      auto right = node(p, out, productOp, {x[p][1], y[p][0]});
      auto local = node(p, out, sumOp, {left, right});
      auto mask = node(p, out, maskOp, {masks[p][0], masks[(p + 2) % 3][1]});
      product[p][0] = node(p, out, sumOp, {local, mask});
    }
    for (unsigned p = 0; p < 3; ++p) {
      unsigned prev = (p + 2) % 3;
      product[prev][1] = node(prev, out, Transfer{p}, {product[p][0]});
    }
    return product;
  }

  Replicated combine(Binary op, const Replicated &a, const Replicated &b) {
    return slots([&](unsigned p, size_t s) { return bin(op, a[p][s], b[p][s]); });
  }

  Replicated shift(const Replicated &x, Shape shape, ShiftKind kind, unsigned bits) {
    return slots([&](unsigned p, size_t s) {
      return node(p, shape, Shift{bits, kind}, {x[p][s]});
    });
  }

  // SPU A2B: split the two locally available arithmetic summands into
  // boolean RSS, then add them modulo 2^64 with the parallel prefix adder.
  Replicated arithmeticToBoolean(const Replicated &a, Shape shape) {
    auto m = split(0, bin(Binary::Add, a[0][0], a[0][1]), true);
    auto n = slots([&](unsigned p, size_t s) {
      return (p + s) % 3 == 2 ? a[p][s] : node(p, shape, Literal{{0}});
    });
    return booleanAdd(m, n, shape);
  }

  Replicated booleanAdd(const Replicated &m, const Replicated &n, Shape shape) {
    auto different = combine(Binary::Xor, m, n);
    auto propagate = different;
    auto generate = multiply(m, n, shape, Binary::And);
    for (unsigned d = 1; d < 64; d *= 2) {
      auto carried = multiply(propagate, shift(generate, shape, ShiftKind::Left, d),
                              shape, Binary::And);
      generate = combine(Binary::Xor, generate, carried);
      if (d < 32)
        propagate = multiply(propagate, shift(propagate, shape, ShiftKind::Left, d),
                             shape, Binary::And);
    }
    return combine(Binary::Xor, different, shift(generate, shape, ShiftKind::Left, 1));
  }

  // SPU B2AByPPA: rank 1 supplies the sum of two independent pair masks.
  // Only ranks 0 and 2 receive the masked opening. Each knows one mask.
  Replicated booleanToArithmetic(const Replicated &x, Shape shape) {
    auto left = pairRandom(1, 0, shape);
    auto right = pairRandom(1, 2, shape);
    auto mask = split(1, bin(Binary::Add, left[0], right[0]), true);
    auto masked = booleanAdd(x, mask, shape);
    auto opened = bin(Binary::Xor, bin(Binary::Xor, masked[0][0], masked[0][1]),
                      send(masked[2][0], 0));
    auto neg = [&](unsigned p, NodeId a) {
      return bin(Binary::Sub, node(p, shape, Literal{{0}}), a);
    };
    return {{{opened, neg(0, left[1])}, {neg(1, left[0]), neg(1, right[0])},
             {neg(2, right[1]), send(opened, 2)}}};
  }

  // ABY3 three-party OT (SPU MulA1B). The sender knows v and two
  // components of the boolean share. Helper and receiver know the third bit.
  // OT delivers only the chosen masked product to the receiver. The sender
  // never learns the choice, and the helper never sees the two ciphertexts.
  Replicated inject(unsigned sender, NodeId v, const Replicated &bit) {
    unsigned helper = (sender + 1) % 3, receiver = (sender + 2) % 3;
    auto shape = graph_.nodes[v].shape;
    auto a = pairRandom(sender, receiver, shape);
    auto b = pairRandom(sender, helper, shape);
    auto masks = bin(Binary::Add, a[0], b[0]);
    auto known = bin(Binary::Xor, bit[sender][0], bit[sender][1]);
    auto zero = node(sender, shape, Literal{{0}});
    auto m0 = node(sender, shape, Select{}, {known, zero, v});
    auto m1 = node(sender, shape, Select{}, {known, v, zero});
    auto pad0 = pairRandom(sender, helper, shape);
    auto pad1 = pairRandom(sender, helper, shape);
    auto c0 = send(bin(Binary::Xor, bin(Binary::Sub, m0, masks), pad0[0]), receiver);
    auto c1 = send(bin(Binary::Xor, bin(Binary::Sub, m1, masks), pad1[0]), receiver);
    auto pad = node(helper, shape, Select{}, {bit[helper][1], pad0[1], pad1[1]});
    auto selected = node(receiver, shape, Select{}, {bit[receiver][0], c0, c1});
    auto last = bin(Binary::Xor, selected, send(pad, receiver));
    Replicated product;
    product[sender] = {a[0], b[0]};
    product[helper] = {b[1], send(last, helper)};
    product[receiver] = {last, a[1]};
    return product;
  }

  // d == 0 exactly when (d0 + d1) and -d2 have identical FM64 bits.
  // Mask the former as boolean RSS. The latter is already replicated on
  // P2/P3, so each matching bit can be computed without opening either word.
  Replicated equal(const Replicated &a, const Replicated &b, Shape shape) {
    auto d = combine(Binary::Sub, a, b);
    auto first = split(0, bin(Binary::Add, d[0][0], d[0][1]), true);
    auto matches = slots([&](unsigned p, size_t s) {
      auto component = (p + s) % 3;
      auto value = first[p][s];
      if (component == 2) {
        auto negative = bin(Binary::Sub, node(p, shape, Literal{{0}}), d[p][s]);
        value = bin(Binary::Xor, value, negative);
      }
      if (component == 0)
        value = bin(Binary::Xor, value, node(p, shape, Literal{{UINT64_MAX}}));
      return value;
    });
    for (unsigned d = 32; d; d /= 2)
      matches = multiply(matches, shift(matches, shape, ShiftKind::Right, d), shape, Binary::And);
    return slots([&](unsigned p, size_t s) {
      return bin(Binary::And, matches[p][s], node(p, shape, Literal{{1}}));
    });
  }

  // A public value in component zero and zeros in the remaining components
  // represents that value under either arithmetic or binary replication.
  Replicated replicatedPublic(Shape shape, const Literal &value) {
    return slots([&](unsigned p, size_t s) {
      return node(p, shape, (p + s) % 3 == 0 ? value : Literal{{0}});
    });
  }

  // For signed integer IDs the two signs implement 0 <= id < n. Subtraction
  // wrapping for a negative int64 is harmless since the first condition fails.
  Replicated validIds(const Replicated &ids, const Replicated &below, Shape shape) {
    auto topBit = [&](const Replicated &v) {
      return shift(arithmeticToBoolean(v, shape), shape, ShiftKind::Right, 63);
    };
    auto nonnegative = combine(Binary::Xor, topBit(ids), replicatedPublic(shape, Literal{{1}}));
    return multiply(nonnegative, topBit(below), shape, Binary::And);
  }

  // Build arithmetic RSS of a random cyclic shift of each public unit vector,
  // then publicly align it to its masked ID. The cyclic rotations use the two
  // additive paths of Araki et al., CCS 2021, Fig. 5. Opposite masks cancel
  // when the paths rejoin. All masks and offsets are fresh for each replay.
  Replicated arithmeticOneHot(const Replicated &ids, Shape out) {
    const size_t count = out.rows(), depth = out.cols();
    if (depth == 0 || count == 0) return replicatedPublic(out, Literal{{0}});
    size_t period = 1;
    while (period <= depth) {
      if (period > SIZE_MAX / 2) throw std::overflow_error("one-hot address domain");
      period *= 2;
    }
    Shape words{{count}}, shape{{count, period}};
    shape.bytes();
    auto bound = replicatedPublic(words, Literal{{depth}});
    auto delta = combine(Binary::Sub, ids, bound);
    auto valid = validIds(ids, delta, words);
    auto validA = inject(0, node(0, words, Literal{{1}}), valid);
    auto safe = combine(Binary::Add, bound, multiply(validA, delta, words, Binary::Mul));

    std::array<std::array<NodeId, 2>, 3> offsets;
    for (unsigned p = 0; p < 3; ++p)
      offsets[p] = pairRandom(p, (p + 1) % 3, words);
    auto rotate = [&](unsigned edge, unsigned party, NodeId value) {
      return node(party, shape, RotateRows{period}, {value, offsets[edge][party != edge]});
    };
    Literal first;
    first.words.resize(period);
    first.words[0] = 1;
    auto firstRow = node(0, {{period}}, std::move(first));
    Layout tile{};
    tile.rank = 2;
    tile.dimensions[0] = count;
    tile.dimensions[1] = period;
    tile.strides[1] = 1;
    auto unit = node(0, shape, tile, {firstRow});
    auto z12 = pairRandom(0, 1, shape);
    auto z31 = pairRandom(2, 0, shape);
    auto z23 = pairRandom(1, 2, shape);
    auto a = pairRandom(0, 2, shape);
    auto b = pairRandom(0, 1, shape);
    auto x1 = rotate(0, 0, bin(Binary::Add, unit, z12[0]));
    auto y1 = rotate(0, 1, bin(Binary::Sub, node(1, shape, Literal{{0}}), z12[1]));
    auto x2 = rotate(2, 0, bin(Binary::Add, x1, z31[1]));
    auto y1at2 = send(y1, 2);
    auto x2at1 = send(x2, 1);
    auto y2 = rotate(2, 2, bin(Binary::Sub, y1at2, z31[0]));
    auto x3 = rotate(1, 1, bin(Binary::Add, x2at1, z23[0]));
    auto y3 = rotate(1, 2, bin(Binary::Sub, y2, z23[1]));
    auto left = bin(Binary::Sub, x3, b[1]), right = bin(Binary::Sub, y3, a[1]);
    auto leftAt2 = send(left, 2), rightAt1 = send(right, 1);
    Replicated randomUnit = {{{a[0], b[0]},
                              {b[1], bin(Binary::Add, left, rightAt1)},
                              {bin(Binary::Add, leftAt2, right), a[1]}}};

    // The sum of all three pairwise offsets gives the unit vector's position.
    // Only the low address bits of a masked difference share leave its owner.
    auto diff = slots([&](unsigned p, size_t slot) {
      auto r = slot == 0 ? offsets[(p + 2) % 3][1] : offsets[p][0];
      auto difference = bin(Binary::Sub, safe[p][slot], r);
      return bin(Binary::And, difference, node(p, words, Literal{{period - 1}}));
    });
    std::array<NodeId, 3> opened;
    for (unsigned p = 0; p < 3; ++p) {
      auto missing = send(diff[(p + 2) % 3][0], p);
      opened[p] = bin(Binary::Add, bin(Binary::Add, diff[p][0], diff[p][1]), missing);
    }
    return slots([&](unsigned p, size_t s) {
      return node(p, out, RotateRows{period}, {randomUnit[p][s], opened[p]});
    });
  }

  // TruncPrSp (Dalskov, Escudero & Keller), with SPU's signed bias.
  // For -2^62 <= x < 2^62, x + 2^62 has a zero high bit. All arithmetic
  // below is FM64; only the two computing parties open the masked word.
  Replicated truncate(const Replicated &x, Shape out, unsigned bits) {
    if (bits == 63) {
      // The bias must be divisible by the divisor. Two independent
      // stochastic shifts preserve the expectation and the adjacent outputs.
      auto first = truncate(x, out, 62);
      return truncate(first, out, 1);
    }
    const unsigned a = nextTruncParty_, b = (a + 1) % 3, h = (a + 2) % 3;
    nextTruncParty_ = b;
    auto literal = [&](unsigned p, uint64_t value) {
      return node(p, out, Literal{{value}});
    };
    auto shiftLocal = [&](NodeId v, ShiftKind kind, unsigned amount) {
      return node(graph_.nodes.at(v).party, out, Shift{amount, kind}, {v});
    };
    auto middleBits = [&](NodeId v) {
      return shiftLocal(shiftLocal(v, ShiftKind::Left, 1), ShiftKind::Right, bits + 1);
    };

    auto ra = pairRandom(a, h, out), rb = pairRandom(b, h, out);
    auto r = bin(Binary::Add, ra[1], rb[1]);
    // B derives one additive share of each correction from its edge to H.
    // H supplies the complementary shares to A. The two pads are independent.
    auto topB = pairRandom(b, h, out), midB = pairRandom(b, h, out);
    auto topA = send(bin(Binary::Sub, shiftLocal(r, ShiftKind::Right, 63), topB[1]), a);
    auto midA = send(bin(Binary::Sub, middleBits(r), midB[1]), a);

    auto biased = bin(Binary::Add, bin(Binary::Add, x[a][0], x[a][1]),
                      literal(a, uint64_t{1} << 62));
    auto ca = bin(Binary::Add, biased, ra[0]);
    auto cb = bin(Binary::Add, x[b][1], rb[0]);
    auto openA = bin(Binary::Add, ca, send(cb, a));
    auto openB = bin(Binary::Add, cb, send(ca, b));

    // b' = msb(r) XOR msb(c). If msb(c)=1, negate both shares of
    // msb(r) and add one on A only. The same holds after scaling by 2^(63-m).
    auto corrected = [&](unsigned p, NodeId c, NodeId top, NodeId mid) {
      auto msb = shiftLocal(c, ShiftKind::Right, 63);
      auto neg = bin(Binary::Sub, literal(p, p == a ? 1 : 0), top);
      auto bit = node(p, out, Select{}, {msb, top, neg});
      return bin(Binary::Sub, shiftLocal(bit, ShiftKind::Left, 63 - bits), mid);
    };
    auto ya = bin(Binary::Add, middleBits(openA), corrected(a, openA, topA, midA));
    ya = bin(Binary::Sub, ya, literal(a, uint64_t{1} << (62 - bits)));
    auto yb = corrected(b, openB, topB[0], midB[0]);

    auto left = pairRandom(a, h, out), right = pairRandom(b, h, out);
    ya = bin(Binary::Sub, ya, left[0]);
    yb = bin(Binary::Sub, yb, right[0]);
    Replicated result;
    result[a] = {left[0], bin(Binary::Add, ya, send(yb, a))};
    result[b] = {bin(Binary::Add, yb, send(ya, b)), right[0]};
    result[h] = {right[1], left[1]};
    return result;
  }
};
}  // namespace

ProtocolGraph lowerAby3(mlir::ModuleOp module, const Protocol &protocol,
                        const std::optional<std::vector<unsigned>> &owners) {
  if (protocol.name != "aby3" || mlir::failed(verifyHal(module, protocol)))
    throw std::runtime_error("expected verified ABY3 FM64 HAL");
  mlir::OwningOpRef<mlir::ModuleOp> expanded(module.clone());
  expandGelu(*expanded, protocol);
  return Builder().build(expanded->lookupSymbol<mlir::func::FuncOp>("main"), owners);
}
}  // namespace gpu_mpc::aby3
