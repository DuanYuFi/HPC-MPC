#include "mlir/IR/Verifier.h"
#include "src/pphlo_to_hal/native/Dialect.h"
#include "src/pphlo_to_hal/native/Protocol.h"

using namespace mlir;
namespace gpu_mpc {
namespace {
using Tensor = RankedTensorType;
LogicalResult verifyCallback(Operation *op) {
  bool permute = isa<hal::Permute>(op);
  auto args = op->getOperands();
  if (args.empty() || args.size() != op->getNumResults())
    return op->emitOpError("invalid sort arity");
  Tensor first = cast<Tensor>(args.front().getType());
  auto dim = op->getAttrOfType<IntegerAttr>("dimension");
  int64_t axis = dim ? dim.getInt() : 0;
  if (axis < 0 || axis >= first.getRank() ||
      (permute ? !dim : first.getRank() != 1))
    return op->emitOpError("invalid sort axis");
  auto &body = op->getRegion(0).front();
  if (body.empty() || !isa<hal::HalYield>(body.back()) ||
      body.getNumArguments() != args.size() * (permute ? 1 : 2))
    return op->emitOpError("invalid sort callback");
  auto yielded = body.back().getOperands();
  if (yielded.size() != (permute ? args.size() : 1))
    return op->emitOpError("invalid callback result arity");
  for (size_t i = 0; i < args.size(); ++i) {
    auto in = cast<Tensor>(args[i].getType()),
         out = cast<Tensor>(op->getResult(i).getType());
    if (in.getShape() != first.getShape() ||
        out.getShape() != first.getShape() ||
        in.getElementType() != out.getElementType() ||
        (!permute && in != out) || (in.getEncoding() && !out.getEncoding()))
      return op->emitOpError("invalid sort tensor type");
    auto inputRow = Tensor::get({permute ? first.getDimSize(axis) : 1},
                                in.getElementType(), in.getEncoding());
    if (permute) {
      auto outputRow = Tensor::get({first.getDimSize(axis)},
                                   out.getElementType(), out.getEncoding());
      if (body.getArgument(i).getType() != inputRow ||
          yielded[i].getType() != outputRow)
        return op->emitOpError("permutation callback signature mismatch");
    } else if (body.getArgument(2 * i).getType() != inputRow ||
               body.getArgument(2 * i + 1).getType() != inputRow)
      return op->emitOpError("comparator argument mismatch");
  }
  if (!permute &&
      (yielded.front().getType() !=
           Tensor::get({1}, IntegerType::get(op->getContext(), 1)) ||
       !op->getAttrOfType<BoolAttr>("is_stable")))
    return op->emitOpError("invalid public comparator");
  return success();
}
LogicalResult verifyLayout(Operation *op, Tensor out) {
  StringRef name = op->getName().stripDialect();
  if (op->getNumOperands() == 0)
    return op->emitOpError("expected input");
  Tensor in = cast<Tensor>(op->getOperand(0).getType());
  auto arr = [&](StringRef key) {
    return op->getAttrOfType<DenseI64ArrayAttr>(key);
  };
  auto axesValid = [](ArrayRef<int64_t> dims, int64_t rank) {
    llvm::SmallDenseSet<int64_t> used;
    return llvm::all_of(dims, [&](int64_t d) {
      return d >= 0 && d < rank && used.insert(d).second;
    });
  };
  if (name == "transpose" || name == "broadcast_to" || name == "reverse") {
    auto attr = arr(name == "transpose" ? "permutation"
                    : name == "reverse" ? "dimensions"
                                        : "broadcast_dimensions");
    if (!attr)
      return op->emitOpError("missing dimensions");
    SmallVector<int64_t> dims(attr.asArrayRef());
    if (name == "broadcast_to" && dims.empty())
      for (int64_t d = out.getRank() - in.getRank(); d < out.getRank(); ++d)
        dims.push_back(d);
    if (!axesValid(dims, out.getRank()))
      return op->emitOpError("invalid axes");
    if (name == "reverse")
      return in == out
                 ? success()
                 : LogicalResult(op->emitOpError("reverse shape mismatch"));
    if (dims.size() != in.getRank() ||
        (name == "transpose" && in.getRank() != out.getRank()))
      return op->emitOpError("invalid rank");
    for (size_t i = 0; i < dims.size(); ++i) {
      bool legal = name == "transpose"
                       ? in.getDimSize(dims[i]) == out.getDimSize(i)
                       : (in.getDimSize(i) == 1 ||
                          in.getDimSize(i) == out.getDimSize(dims[i]));
      if (!legal)
        return op->emitOpError("incompatible dimensions");
    }
  } else if (name == "slice" || name == "pad") {
    bool pad = name == "pad";
    auto a = arr(pad ? "edge_padding_low" : "start_indices"),
         z = arr(pad ? "edge_padding_high" : "limit_indices"),
         step = arr(pad ? "interior_padding" : "strides");
    if (!a || !z || !step || a.size() != in.getRank() ||
        z.size() != in.getRank() || step.size() != in.getRank() ||
        out.getRank() != in.getRank() ||
        (pad && cast<Tensor>(op->getOperand(1).getType()).getRank() != 0))
      return op->emitOpError("invalid layout ranks");
    for (int i = 0; i < in.getRank(); ++i) {
      int64_t lo = a[i], hi = z[i], st = step[i], n = in.getDimSize(i);
      if (pad) {
        if (st < 0 ||
            lo + hi + n + std::max<int64_t>(0, n - 1) * st != out.getDimSize(i))
          return op->emitOpError("invalid padding");
      } else if (lo < 0 || hi < lo || hi > n || st <= 0 ||
                 (hi - lo + st - 1) / st != out.getDimSize(i))
        return op->emitOpError("invalid slice bounds or shape");
    }
  } else if (name == "concatenate") {
    auto axis = op->getAttrOfType<IntegerAttr>("dimension");
    if (!axis || axis.getInt() < 0 || axis.getInt() >= out.getRank())
      return op->emitOpError("invalid axis");
    int64_t total = 0;
    for (Type type : op->getOperandTypes()) {
      auto t = cast<Tensor>(type);
      if (t.getRank() != out.getRank())
        return op->emitOpError("concatenation rank mismatch");
      for (int d = 0; d < t.getRank(); ++d)
        if (d != axis.getInt() && t.getDimSize(d) != out.getDimSize(d))
          return op->emitOpError("incompatible shape");
      total += t.getDimSize(axis.getInt());
    }
    if (total != out.getDimSize(axis.getInt()))
      return op->emitOpError("concatenation length mismatch");
  }
  return success();
}
LogicalResult verifyInstruction(Operation *op, const Protocol &protocol) {
  StringRef name = op->getName().stripDialect();
  StringRef ns = op->getName().getDialectNamespace();
  auto bad = [&](StringRef message) { return op->emitOpError(message); };
  SmallVector<Type> types(op->getOperandTypes());
  llvm::append_range(types, op->getResultTypes());
  for (Type t : types) {
    if (t.isInteger(1))
      continue;
    auto tensor = dyn_cast<RankedTensorType>(t);
    if (!tensor || !tensor.hasStaticShape() || representation(t) == '?')
      return bad("expected a static P/A/B tensor");
    if (!isa<IntegerType, FloatType, ComplexType>(tensor.getElementType()))
      return bad("unsupported logical element type");
  }
  if (ns == "func" && name == "func") {
    auto type = op->getAttrOfType<TypeAttr>("function_type");
    auto fn = type ? dyn_cast<FunctionType>(type.getValue()) : FunctionType();
    if (!fn || op->getRegion(0).empty())
      return bad("expected function definition");
    for (Type arg : fn.getInputs())
      if (representation(arg) == '?' || !cast<Tensor>(arg).hasStaticShape())
        return bad("expected a static P/A/B tensor argument");
    return success();
  }
  if (ns == "func" && name == "return")
    return success();
  if (ns == "scf" && (name == "if" || name == "while" || name == "yield" ||
                      name == "condition"))
    return success();
  if (ns == "builtin" && name == "module")
    return success();
  if (ns != "hal" || !op->isRegistered())
    return bad("unexpected operation in final HAL");
  auto args = op->getOperands();
  DictionaryAttr attrs = op->getAttrDictionary();
  if (isa<hal::Permute, hal::PublicSort>(op))
    return verifyCallback(op);
  if (isa<hal::HalYield>(op))
    return isa<hal::Permute, hal::PublicSort, hal::ProtocolCall>(
               op->getParentOp())
               ? success()
               : LogicalResult(bad("unexpected hal.yield"));
  if (isa<hal::PublicTopK>(op)) {
    auto in = cast<Tensor>(args.front().getType());
    auto k = attrs.getAs<IntegerAttr>("k");
    auto hi = attrs.getAs<IntegerAttr>("k_hi");
    if (!k || !attrs.getAs<BoolAttr>("largest") || in.getEncoding() ||
        in.getRank() != 1 || op->getNumResults() < 1 || op->getNumResults() > 2)
      return bad("invalid public Top-K contract");
    int64_t n = hi && hi.getInt() != -1 ? hi.getInt() : k.getInt();
    if (k.getInt() <= 0 || k.getInt() > n || n > in.getDimSize(0))
      return bad("invalid Top-K bounds");
    for (auto [i, t] : llvm::enumerate(op->getResultTypes()))
      if (t != Tensor::get({n}, i ? IntegerType::get(op->getContext(), 64)
                                  : in.getElementType()))
        return bad("invalid Top-K result");
    return success();
  }
  const Capability *kernel = nullptr;
  if (auto call = dyn_cast<hal::ProtocolCall>(op)) {
    kernel = protocol.named(call.getKernel());
    if (!kernel || kernel->standard || kernel->semantic != call.getSemantic() ||
        call.getSignature() != kernel->inputs + "->" + kernel->outputs)
      return bad("undeclared external kernel or semantic mismatch");
    for (Region &region : op->getRegions())
      if (!region.hasOneBlock() || region.front().empty() ||
          !isa<hal::HalYield>(region.front().back()))
        return bad("invalid protocol callback");
    attrs = call.getSourceAttrs();
  } else {
    kernel = protocol.named(name);
    if (kernel && !kernel->standard)
      return bad("external kernels require hal.protocol_call");
  }
  if (kernel) {
    if (!kernel->accepts(args, attrs) ||
        kernel->outputs.size() != op->getNumResults())
      return bad(
          "kernel operand signature, precondition or result arity mismatch");
    for (auto [t, r] : llvm::zip(op->getResultTypes(), kernel->outputs))
      if (representation(t) != r)
        return bad("kernel result share mismatch");
  } else if (name != "public" && name != "constant" && name != "iota" &&
             name != "get_boolean_value" && name != "dbg_print" &&
             name != "bitcast" && name != "reshape" && name != "transpose" &&
             name != "real" && name != "imag" && name != "complex" &&
             name != "rng_uniform" && name != "slice" && name != "pad" &&
             name != "reverse" && name != "broadcast_to" &&
             name != "concatenate")
    return bad("kernel unavailable in target protocol");
  if (kernel && kernel->standard &&
      kernel->semantic == "pphlo.custom_call:gpu_mpc.gelu_tanh") {
    auto input = cast<Tensor>(args.front().getType());
    if (input.getRank() != 1 || !input.getElementType().isF32() ||
        input != op->getResult(0).getType())
      return bad("expected matching flat f32 GeLU tensors");
  }
  if (name == "dbg_print")
    return success();
  if (name == "get_boolean_value") {
    auto t = cast<RankedTensorType>(args.front().getType());
    return t.getRank() == 0 && !t.getEncoding() &&
                   t.getElementType().isInteger(1)
               ? success()
               : LogicalResult(bad("expected public scalar i1"));
  }
  if (kernel && !kernel->standard &&
      StringRef(kernel->semantic).starts_with("pphlo.")) {
    StringRef semantic = kernel->semantic;
    if (semantic.consume_front("pphlo.custom_call:")) {
      auto target = attrs.getAs<StringAttr>("call_target_name");
      if (!target || target.getValue() != semantic)
        return bad("custom_call target mismatch");
      if (semantic == "gpu_mpc.one_hot" || semantic == "gpu_mpc.gelu_tanh") {
        if (args.size() != 1 || op->getNumResults() != 1 || op->getNumRegions())
          return bad("expected unary vector kernel");
        auto in = cast<Tensor>(args[0].getType()),
             out = cast<Tensor>(op->getResult(0).getType());
        if (in.getRank() != 1 || out.getRank() != 1 || !in.hasStaticShape() ||
            !out.hasStaticShape() ||
            bool(in.getEncoding()) != bool(out.getEncoding()))
          return bad("expected flat vectors of matching visibility");
        if (semantic == "gpu_mpc.gelu_tanh") {
          if (!in.getElementType().isF32() ||
              out.getElementType() != in.getElementType() ||
              in.getShape() != out.getShape())
            return bad("invalid gelu_tanh vector signature");
        } else {
          auto depth = attrs.getAs<IntegerAttr>("depth");
          if (!depth || !depth.getType().isInteger(64) || depth.getInt() < 0 ||
              !isa<IntegerType>(in.getElementType()) ||
              !out.getElementType().isInteger(1))
            return bad("invalid one_hot vector signature");
          auto n = in.getDimSize(0), m = out.getDimSize(0);
          if (n ? m % n || m / n != depth.getInt() : m != 0)
            return bad(
                "one_hot result length must equal input length times depth");
        }
      }
    }
    if (kernel->semantic == "pphlo.dot") {
      if (args.size() != 2 || op->getNumResults() != 1)
        return bad("invalid dot arity");
      auto left = cast<Tensor>(args[0].getType()),
           right = cast<Tensor>(args[1].getType()),
           result = cast<Tensor>(op->getResult(0).getType());
      if (left.getRank() < 1 || left.getRank() > 2 || right.getRank() < 1 ||
          right.getRank() > 2 || left.getShape().back() != right.getDimSize(0))
        return bad("invalid dot operand dimensions");
      SmallVector<int64_t> shape;
      if (left.getRank() == 2)
        shape.push_back(left.getDimSize(0));
      if (right.getRank() == 2)
        shape.push_back(right.getDimSize(1));
      if (result.getShape() != ArrayRef<int64_t>(shape) ||
          (left.getElementType() == right.getElementType() &&
           result.getElementType() != left.getElementType()))
        return bad("invalid logical dot result");
    }
    return success();
  }
  auto out = cast<RankedTensorType>(op->getResult(0).getType());
  auto input = [&](unsigned i) {
    return cast<RankedTensorType>(args[i].getType());
  };
  StringRef semantic = kernel ? StringRef(kernel->semantic) : StringRef();
  if (name == "rng_uniform") {
    if (out.getEncoding() || input(0) != input(1) || input(0).getEncoding() ||
        input(0).getRank() != 0 ||
        input(0).getElementType() != out.getElementType())
      return bad("invalid uniform range");
    return success();
  }
  if (name == "real" || name == "imag" || name == "complex") {
    bool create = name == "complex";
    auto complex =
        dyn_cast<ComplexType>((create ? out : input(0)).getElementType());
    if (!complex ||
        complex.getElementType() !=
            (create ? input(0) : out).getElementType() ||
        out.getEncoding() != input(0).getEncoding() ||
        out.getShape() != input(0).getShape() ||
        (create && input(0) != input(1)))
      return bad("incompatible complex components");
    return success();
  }
  if (name == "public") {
    semantic = cast<hal::PublicOp>(op).getSemantic();
    if (out.getEncoding() || llvm::any_of(args, [](Value v) {
          return representation(v.getType()) != 'P';
        }))
      return bad("public operation requires public tensors");
    if (semantic.starts_with("ring.")) {
      bool binary = semantic == "ring.add" || semantic == "ring.mul" ||
                    semantic == "ring.and" || semantic == "ring.xor" ||
                    semantic == "ring.rshift" || semantic == "ring.lshift" ||
                    semantic == "ring.arshift";
      if ((!binary && semantic != "ring.trunc") ||
          args.size() != (binary ? 2 : 1))
        return bad("unknown public ring operation or arity mismatch");
    } else {
      bool binary = semantic == "public_div" || semantic == "public_pow" ||
                    semantic == "public_atan2";
      bool unary = llvm::is_contained(
          ArrayRef<StringRef>{"public_exp", "public_log", "public_sine",
                              "public_cosine", "public_asin", "public_acos",
                              "public_reciprocal", "public_erf"},
          semantic);
      if ((!binary && !unary) || args.size() != (binary ? 2 : 1) ||
          !isa<FloatType>(out.getElementType()))
        return bad("invalid public math operation");
    }
  }
  if (semantic == "ring.rsqrt_factors") {
    if (!isa<FloatType>(input(0).getElementType()) ||
        !out.getElementType().isInteger(64) || out.getRank() != 2 ||
        out.getDimSize(0) != 2 || out.getDimSize(1) != input(0).getNumElements())
      return bad("expected two rows of raw FM64 rsqrt factors");
  } else if (semantic == "ring.one_hot") {
    auto ids = input(0);
    auto depth = attrs.getAs<IntegerAttr>("depth");
    if (!depth || !depth.getType().isInteger(64) || depth.getInt() <= 0 ||
        ids.getRank() != 1 ||
        !(ids.getElementType().isInteger(32) || ids.getElementType().isInteger(64)) ||
        !out.getElementType().isInteger(1) || out.getRank() != 2 ||
        out.getDimSize(0) != ids.getDimSize(0) || out.getDimSize(1) != depth.getInt())
      return bad("invalid arithmetic one-hot signature");
  } else if (semantic == "ring.read_rows") {
    auto n = attrs.getAs<IntegerAttr>("rows");
    if (!n || n.getInt() <= 0 || input(0).getShape() != ArrayRef<int64_t>{1} ||
        !isa<IntegerType>(input(0).getElementType()) ||
        input(1).getRank() != 2 || out.getRank() != 2 ||
        out.getDimSize(0) != n.getInt() ||
        n.getInt() > input(1).getDimSize(0) ||
        out.getDimSize(1) != input(1).getDimSize(1) ||
        out.getElementType() != input(1).getElementType())
      return bad("invalid ORAM row-read signature");
  } else if (semantic == "ring.mmul") {
    auto x = input(0), y = input(1);
    if (x.getRank() < 1 || x.getRank() > 2 || y.getRank() < 1 ||
        y.getRank() > 2 || x.getShape().back() != y.getDimSize(0) ||
        out.getRank() != 2 ||
        out.getDimSize(0) != (x.getRank() == 2 ? x.getDimSize(0) : 1) ||
        out.getDimSize(1) != (y.getRank() == 2 ? y.getDimSize(1) : 1))
      return bad("invalid matrix dimensions");
  } else if (!semantic.empty()) {
    for (Value v : args)
      if (cast<RankedTensorType>(v.getType()).getShape() != out.getShape())
        return bad("elementwise shape mismatch");
  }
  if ((semantic == "ring.mul" || semantic == "ring.mmul") &&
      isa<FloatType>(input(0).getElementType()) &&
      isa<FloatType>(input(1).getElementType()) &&
      !out.getElementType().isInteger(64))
    return bad("two fixed-point operands require raw i64 product");
  if (semantic == "ring.round_div" &&
      (input(0) != input(1) || input(0) != out || out.getEncoding() ||
       !out.getElementType().isInteger(64)))
    return bad("rounded division requires matching public i64 tensors");
  if ((semantic == "ring.msb" || semantic == "ring.equal") &&
      !out.getElementType().isInteger(1))
    return bad("expected predicate result");
  if (semantic.starts_with("ring.")) {
    for (Type t : types)
      if (!isa<IntegerType, FloatType>(cast<Tensor>(t).getElementType()))
        return bad("expected real ring elements");
    if (semantic.ends_with("shift") &&
        !isa<IntegerType>(input(1).getElementType()))
      return bad("shift counts must be integers");
  }
  if (semantic == "ring.trunc") {
    auto bits = attrs.getAs<IntegerAttr>("bits");
    if (!bits || bits.getInt() < 1 || bits.getInt() > 63 ||
        !attrs.getAs<BoolAttr>("positive"))
      return bad("invalid truncation parameters");
  }
  if (semantic.starts_with("share.") &&
      input(0).getElementType() != out.getElementType())
    return bad("share conversion changed logical element type");
  if (name == "constant") {
    if (cast<hal::Constant>(op).getValue().getType() != out ||
        out.getEncoding())
      return bad("invalid public constant");
  } else if (name == "iota") {
    if (out.getEncoding() || out.getRank() != 1)
      return bad("iota requires public vector output");
  } else if (semantic.empty()) {
    for (Value v : args) {
      auto t = cast<RankedTensorType>(v.getType());
      if (t.getEncoding() != out.getEncoding() ||
          (name != "bitcast" && t.getElementType() != out.getElementType()))
        return bad("layout operation changed representation or element type");
    }
    if (failed(verifyLayout(op, out)))
      return failure();
    if (name == "reshape" && input(0).getNumElements() != out.getNumElements())
      return bad("reshape changes element count");
    if (name == "bitcast" && input(0).getShape() != out.getShape())
      return bad("bitcast changes shape");
  }
  return success();
}
} // namespace
LogicalResult verifyHal(ModuleOp module, const Protocol &protocol) {
  auto version = module->getAttrOfType<IntegerAttr>("hal.version");
  auto target = module->getAttrOfType<StringAttr>("hal.target");
  auto profile = module->getAttrOfType<StringAttr>("hal.protocol");
  if (!version || version.getInt() != 2 || !target ||
      target.getValue() != "FM64/fxp18" || !profile ||
      profile.getValue() != protocol.name)
    return module.emitError("HAL version, target or protocol mismatch");
  if (failed(verify(module)))
    return failure();
  return failure(module
                     .walk([&](Operation *op) {
                       return failed(verifyInstruction(op, protocol))
                                  ? WalkResult::interrupt()
                                  : WalkResult::advance();
                     })
                     .wasInterrupted());
}
} // namespace gpu_mpc
