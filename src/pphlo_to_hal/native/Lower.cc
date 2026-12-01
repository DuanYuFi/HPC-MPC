#include "src/pphlo_to_hal/native/Lowering.h"
namespace gpu_mpc {
namespace lowering {
Values Lower::lower(Operation &s, Values args, ArrayRef<Tensor> outs,
                    IRMapping &env, ArrayRef<int64_t> batch) {
  StringRef name = s.getName().stripDialect();
  if (s.getName().getDialectNamespace() != "pphlo")
    error("unexpected input operation");
  std::string semantic = s.getName().getStringRef().str();
  if (name == "custom_call")
    semantic += ":" + s.getAttrOfType<StringAttr>("call_target_name").str();
  if (semantic == "pphlo.custom_call:gpu_mpc.embedding" ||
      semantic == "pphlo.custom_call:gpu_mpc.one_hot" ||
      semantic == "pphlo.custom_call:gpu_mpc.gelu_tanh")
    return {composite(s, semantic, args, outs)};
  auto *cap = profile.find(semantic, args, s.getAttrDictionary(), outs);
  if (!cap && args.size() == 2 &&
      llvm::is_contained(ArrayRef<StringRef>{"add", "multiply", "equal",
                                             "not_equal", "and", "or", "xor",
                                             "maximum", "minimum"},
                         name)) {
    std::swap(args[0], args[1]);
    cap = profile.find(semantic, args, s.getAttrDictionary(), outs);
    if (!cap)
      std::swap(args[0], args[1]);
  }
  if (cap) {
    Operation *call;
    auto results = invoke(*cap, args, outs, s.getAttrDictionary(), &call,
                          s.getNumRegions());
    for (auto [src, dest] : llvm::zip(s.getRegions(), call->getRegions())) {
      if (!src.hasOneBlock())
        error("expected single-block protocol callback");
      OpBuilder::InsertionGuard guard(b);
      Block *entry = b.createBlock(&dest);
      for (auto arg : src.front().getArguments())
        entry->addArgument(convertType(arg.getType()), arg.getLoc());
      op("yield", block(src.front(), entry->getArguments(), env), {});
    }
    return results;
  }
  if (name == "free")
    return {};
  if (name == "custom_call" && semantic == "pphlo.custom_call:spu.dbg_print") {
    op("dbg_print", args, {}, {});
    return {};
  }
  if (outs.empty())
    error("unsupported operation " + semantic);
  Tensor t = outs.front();
  Type dt = t.getElementType();
  Value x = args.empty() ? Value() : args.front(),
        y = args.size() < 2 ? Value() : args[1];
  if (name == "real" || name == "imag") {
    if (!isa<ComplexType>(dtype(x)))
      return {name == "real" ? x : share(literal(x, 0), rep(x))};
    return {one(name, x, withRep(t, rep(x)))};
  }
  if (name == "complex") {
    char r = rep(x) == 'P' ? rep(y) : rep(x);
    return {one(name, {share(x, r), share(y, r)}, withRep(t, r))};
  }
  if (name == "rng")
    return {one("rng_uniform", args, t)};
  if (name == "constant") {
    auto val = s.getAttrOfType<ElementsAttr>("value");
    if (auto complex = dyn_cast<ComplexType>(t.getElementType())) {
      auto base = Tensor::get(cast<Tensor>(val.getType()).getShape(),
                              complex.getElementType());
      SmallVector<APFloat> real, imag;
      for (const auto z :
           cast<DenseElementsAttr>(val).getValues<std::complex<APFloat>>()) {
        real.push_back(z.real());
        imag.push_back(z.imag());
      }
      auto part = [&](ArrayRef<APFloat> values) {
        return one(
            "constant", {}, base,
            {b.getNamedAttr("value", DenseElementsAttr::get(base, values))});
      };
      Value v =
          one("complex", {part(real), part(imag)}, cast<Tensor>(val.getType()));
      return {batch.empty() ? v : broadcast(v, t.getShape(), {})};
    }
    Value v = one("constant", {}, cast<Tensor>(val.getType()),
                  {b.getNamedAttr("value", val)});
    if (!batch.empty())
      v = broadcast(v, t.getShape(), {});
    return {v};
  }
  if (name == "convert") {
    if (representation(t) == 'P' && rep(x) != 'P')
      x = share(x, 'P');
    if (representation(t) != 'P' && rep(x) == 'P')
      x = share(x, representation(t));
    return {dtypeCast(x, dt)};
  }
  if (name == "bitcast_convert")
    return {one("bitcast", x, withRep(t, rep(x)))};
  if (name == "reshape")
    return {reshape(x, t.getShape())};
  if (name == "broadcast_as")
    return {broadcast(x, t.getShape(), {})};
  if (name == "broadcast" || name == "transpose" || name == "slice" ||
      name == "reverse")
    return {one(name == "broadcast" ? "broadcast_to" : name, args,
                withRep(t, rep(x)), Attrs(s.getAttrs()))};
  if (name == "pad" || name == "concatenate") {
    char cls = rep(x);
    for (Value v : args)
      if (rep(v) != cls)
        cls = 'A';
    for (Value &v : args)
      v = share(v, cls);
    return {one(name, args, withRep(t, cls), Attrs(s.getAttrs()))};
  }
  if (name == "iota")
    return {share(iota(t.getShape(), dt,
                       s.getAttrOfType<IntegerAttr>("iota_dimension").getInt()),
                  representation(t))};
  if (name == "epsilon")
    return {share(literal(t, std::ldexp(1., -18)), representation(t))};
  if (name == "sort" || name == "simple_sort")
    return sort(s, args, outs, env);
  if (name == "argmax" || name == "select_and_scatter" ||
      name == "maxpool_scatter")
    return window(s, args, outs, env);
  if (name == "dynamic_update_slice")
    return {updateSlice(x, y, ValueRange(args).drop_front(2))};
  if (name == "if" || name == "while")
    return control(s, args, outs, env);
  if (name == "reduce" || name == "reduce_window")
    return reduce(s, args, outs, env);
  if (name == "dynamic_slice")
    return {dynamicSlice(x, ValueRange(args).drop_front(), t)};
  if (name == "dot_general" || name == "convolution")
    return layout(s, args, outs);
  if (name == "dot")
    return {matrix(x, y, t)};
  if (name == "custom_call") {
    if (semantic == "pphlo.custom_call:mhlo.topk")
      return sort(s, args, outs, env,
                  s.getAttrOfType<DictionaryAttr>("mhlo.attributes"));
    if (semantic == "pphlo.custom_call:spu.gather")
      return {
          gather(x, y, t, s.getAttrOfType<DictionaryAttr>("pphlo.attributes"))};
    if (semantic == "pphlo.custom_call:mhlo.erf") {
      if (rep(x) == 'P')
        return {publicMath("erf", x)};
      Value sign = msb(x), ax = select(sign, neg(x), x), unit = literal(x, 1);
      Value p = polynomial(ax, {1, .278393, .230389, .000972, .078108}, true);
      Value r = sub(unit, reciprocal(square(square(p)), {}, true));
      r = select(less(ax, literal(x, 3)), r, unit);
      return {select(sign, neg(r), r)};
    }
    if (semantic == "pphlo.custom_call:spu.prefer_a")
      return {rep(x) == 'P' ? x : share(x, 'A')};
    if (semantic == "pphlo.custom_call:spu.make_cached_var" ||
        semantic == "pphlo.custom_call:spu.drop_cached_var" ||
        semantic == "pphlo.custom_call:example")
      return args;
    if (semantic == "pphlo.custom_call:example_binary")
      return {share(literal(t, 0), representation(t))};
  }
  if (y && dtype(x) != dtype(y) &&
      llvm::is_contained(ArrayRef<StringRef>{"add", "subtract", "equal",
                                             "not_equal", "less", "less_equal",
                                             "greater", "greater_equal",
                                             "divide"},
                         name)) {
    auto priority = [](Type t) {
      if (auto i = dyn_cast<IntegerType>(t))
        return int(2 * i.getWidth() + i.isUnsigned());
      return 256 + int(t.getIntOrFloatBitWidth());
    };
    Type common = priority(dtype(x)) > priority(dtype(y)) ? dtype(x) : dtype(y);
    args[0] = x = dtypeCast(x, common);
    args[1] = y = dtypeCast(y, common);
  }
  if (name == "add")
    return {add(x, y, dt)};
  if (name == "subtract")
    return {sub(x, y)};
  if (name == "negate")
    return {neg(x)};
  if (name == "multiply") {
    for (unsigned i : {1u, 0u}) {
      auto *owner = s.getOperand(i).getDefiningOp();
      if (!owner || owner->getName().getStringRef() != "pphlo.constant")
        continue;
      auto fp = owner->getAttrOfType<DenseFPElementsAttr>("value");
      // The extra shift assumes both factors carry the fixed-point scale.
      if (!fp || !fp.isSplat() || !fixed(args[1 - i]))
        break;
      double magnitude =
          std::abs(fp.getSplatValue<APFloat>().convertToDouble());
      if (!(magnitude > 0 && magnitude < std::ldexp(4., -18)))
        break;
      int exponent;
      std::frexp(magnitude, &exponent);
      if (18 - exponent >= 64)
        error("tiny-splat truncation exceeds FM64");
      Value coeff = literal(like(args[i], b.getF64Type()),
                            std::ldexp(magnitude, -exponent));
      return {
          trunc(mul(args[1 - i], coeff, b.getI64Type()), dt, 18 - exponent)};
    }
    return {product(x, y, dt)};
  }
  if (name == "and" || name == "xor")
    return {bits(name, x, y, dt)};
  if (name == "or")
    return {bitOr(x, y)};
  if (name == "not")
    return {invert(x)};
  if (name == "less")
    return {less(x, y)};
  if (name == "greater")
    return {less(y, x)};
  if (name == "greater_equal")
    return {invert(less(x, y))};
  if (name == "less_equal")
    return {invert(less(y, x))};
  if (name == "equal")
    return {equal(x, y)};
  if (name == "not_equal")
    return {invert(equal(x, y))};
  if (name == "select")
    return {select(x, y, args[2])};
  if (name == "maximum")
    return {select(less(x, y), y, x)};
  if (name == "minimum")
    return {select(less(x, y), x, y)};
  if (name == "clamp") {
    Value bounded = select(less(y, x), x, y);
    return {select(less(bounded, args[2]), bounded, args[2])};
  }
  return nonlinear(s, args, t);
}

// Convert one isolated function at a time. Region builders may capture outer
// SSA values, so the source stays live until every return has been remapped.
class ConvertFunction : public OpConversionPattern<func::FuncOp> {
public:
  ConvertFunction(MLIRContext *context, const Protocol &protocol)
      : OpConversionPattern(context), protocol(protocol) {}
  LogicalResult
  matchAndRewrite(func::FuncOp fn, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!fn.getBody().hasOneBlock())
      return fn.emitOpError("expected single-block definition");
    SmallVector<Type> inputs;
    for (Type type : fn.getArgumentTypes())
      inputs.push_back(convertType(type));
    auto dest = rewriter.create<func::FuncOp>(
        fn.getLoc(), fn.getName(), rewriter.getFunctionType(inputs, {}));
    for (NamedAttribute attr : fn->getAttrs())
      if (attr.getName() != "function_type" && attr.getName() != "sym_name" &&
          attr.getName() != "arg_attrs")
        dest->setAttr(attr.getName(), attr.getValue());
    Block *entry = dest.addEntryBlock();
    // Match the exact source-to-destination mapping passed into lower.block.
    for (auto [src, dst] : llvm::zip(fn.getArguments(), entry->getArguments()))
      if (auto attrs = fn.getArgAttrDict(src.getArgNumber()))
        for (auto attr : attrs) dest.setArgAttr(dst.getArgNumber(), attr.getName(), attr.getValue());
    rewriter.setInsertionPointToStart(entry);
    Lower lower(rewriter, protocol, fn.getLoc());
    Values results =
        lower.block(fn.front(), entry->getArguments(), IRMapping());
    dest.setType(
        rewriter.getFunctionType(inputs, ValueRange(results).getTypes()));
    rewriter.create<func::ReturnOp>(fn.front().back().getLoc(), results);
    rewriter.eraseOp(fn);
    return success();
  }

private:
  const Protocol &protocol;
};

class LowerPass : public PassWrapper<LowerPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerPass)
  explicit LowerPass(const Protocol &p) : protocol(&p) {}
  void runOnOperation() override {
    auto mod = getOperation();
    if (auto version = mod->getAttrOfType<StringAttr>("pphlo.version");
        version && version.getValue() != "0.9.3b0") {
      mod.emitError("unsupported PPHLO version");
      return signalPassFailure();
    }
    llvm::SmallPtrSet<Operation *, 8> sourceFunctions;
    for (Operation &op : mod.getBody()->getOperations()) {
      if (!isa<func::FuncOp>(op)) {
        op.emitError("expected func.func");
        return signalPassFailure();
      }
      sourceFunctions.insert(&op);
    }
    ConversionTarget target(getContext());
    target.addLegalDialect<hal::HalDialect, func::FuncDialect, scf::SCFDialect,
                           BuiltinDialect>();
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp fn) {
      return !sourceFunctions.contains(fn.getOperation());
    });
    RewritePatternSet patterns(&getContext());
    patterns.add<ConvertFunction>(&getContext(), *protocol);
    try {
      if (failed(applyFullConversion(mod, target, std::move(patterns))))
        return signalPassFailure();
    } catch (const std::runtime_error &ex) {
      mod.emitError(ex.what());
      return signalPassFailure();
    }
    OpBuilder b(mod);
    mod->removeAttr("pphlo.version");
    mod->setAttr("hal.version", b.getI64IntegerAttr(2));
    mod->setAttr("hal.target", b.getStringAttr("FM64/fxp18"));
    mod->setAttr("hal.protocol", b.getStringAttr(protocol->name));
  }

private:
  const Protocol *protocol;
};
} // namespace lowering
std::unique_ptr<Pass> createLowerPass(const Protocol &protocol) {
  return std::make_unique<lowering::LowerPass>(protocol);
}
} // namespace gpu_mpc
