#include "src/protocols/aby3/Gelu.h"
#include "src/protocols/aby3/Local.h"
#include <array>
// Differential runner for static tensor-valued HAL programs.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "libspu/core/encoding.h"
#include "libspu/core/type_util.h"
#include "libspu/device/api.h"
#include "libspu/device/pphlo/pphlo_executor.h"
#include "libspu/device/test_utils.h"
#include "libspu/dialect/pphlo/IR/dialect.h"
#include "libspu/kernel/hal/complex.h"
#include "libspu/kernel/hal/constants.h"
#include "libspu/kernel/hal/debug.h"
#include "libspu/kernel/hal/fxp_cleartext.h"
#include "libspu/kernel/hal/permute.h"
#include "libspu/kernel/hal/polymorphic.h"
#include "libspu/kernel/hal/prot_wrapper.h"
#include "libspu/kernel/hal/random.h"
#include "libspu/kernel/hal/ring.h"
#include "libspu/kernel/hal/shape_ops.h"
#include "libspu/kernel/hal/type_cast.h"
#include "libspu/kernel/test_util.h"
#include "libspu/mpc/ab_api.h"
#include "libspu/mpc/aby3/type.h"
#include "libspu/mpc/utils/simulate.h"
#include "llvm/ADT/DenseMap.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "src/pphlo_to_hal/native/Dialect.h"
#include "src/pphlo_to_hal/native/Protocol.h"

namespace {
using namespace spu;
namespace hal = spu::kernel::hal;

DataType dtype(mlir::Type ty) {
  if (auto complex = mlir::dyn_cast<mlir::ComplexType>(ty)) return dtype(complex.getElementType());
  if (ty.isF32()) return DT_F32;
  if (ty.isF64()) return DT_F64;
  if (ty.isF16()) return DT_F16;
  auto i = mlir::cast<mlir::IntegerType>(ty);
  if (i.getWidth() == 1) return DT_I1;
  switch (i.getWidth()) {
    case 8: return i.isUnsigned() ? DT_U8 : DT_I8;
    case 16: return i.isUnsigned() ? DT_U16 : DT_I16;
    case 32: return i.isUnsigned() ? DT_U32 : DT_I32;
    case 64: return i.isUnsigned() ? DT_U64 : DT_I64;
    default: SPU_THROW("unsupported integer width {}", i.getWidth());
  }
}

void checkType(const Value& v, mlir::RankedTensorType t) {
  SPU_ENFORCE(v.shape().ndim() == t.getRank());
  for (int64_t i = 0; i < t.getRank(); ++i)
    SPU_ENFORCE(t.isDynamicDim(i) || t.getDimSize(i) == v.shape()[i]);
  SPU_ENFORCE(v.isComplex() == mlir::isa<mlir::ComplexType>(t.getElementType()));
  SPU_ENFORCE(v.dtype() == dtype(t.getElementType()));
  SPU_ENFORCE(v.isPublic() == !t.getEncoding());
  char share = gpu_mpc::representation(t);
  if (share == 'A')
    SPU_ENFORCE(v.storage_type().isa<AShare>(), "expected arithmetic share");
  if (share == 'B')
    SPU_ENFORCE(v.storage_type().isa<BShare>(), "expected binary share");
}

Value eval(SPUContext* ctx, mlir::Operation& op, const std::vector<Value>& a) {
  auto name = op.getName().getStringRef();
  SPU_ENFORCE(name.consume_front("hal."));
  if (name == "protocol_call") {
    auto kernel = op.getAttrOfType<mlir::StringAttr>("kernel").getValue();
    SPU_THROW("no ABY3 implementation of {}", kernel.str());
  }
  auto t = mlir::cast<mlir::RankedTensorType>(op.getResult(0).getType());
  Shape shape(t.getShape());
  auto dt = dtype(t.getElementType());
  auto dims = [&](llvm::StringRef key) {
    return op.getAttrOfType<mlir::DenseI64ArrayAttr>(key).asArrayRef();
  };
#define MPC1(f) \
  if (name == #f) return mpc::f(ctx, a.at(0)).setDtype(dt, true)
#define MPC2(f) \
  if (name == #f) return mpc::f(ctx, a.at(0), a.at(1)).setDtype(dt, true)
  MPC1(p2a);
  MPC1(a2p);
  MPC1(b2a);
  MPC1(msb_a2b);
  MPC2(add_aa);
  MPC2(mul_aa);
  MPC2(add_ap);
  MPC2(mul_ap);
  MPC2(and_bb);
  MPC2(xor_bb);
  MPC2(and_bp);
  MPC2(xor_bp);
  MPC2(equal_aa);
#undef MPC1
#undef MPC2
  if (name == "rsqrt_factors_b") {
    auto wordType = makeType<mpc::aby3::BShrTy>(PT_U64, 64);
    auto prefix = mpc::cast_type_b(ctx, a[0], wordType);
    NdArrayRef packed(wordType, shape);
    using Slots = std::array<uint64_t, 2>;
    int64_t n = prefix.numel();
    for (int64_t i = 0; i < n; ++i)
      for (size_t s = 0; s < 2; ++s)
        gpu_mpc::aby3::rsqrtFactorWords(prefix.data().at<Slots>(i)[s],
                                         packed.at<Slots>(i)[s],
                                         packed.at<Slots>(n + i)[s]);
    return Value(std::move(packed), dt);
  }
  if (name == "one_hot_a") {
    auto ids = hal::broadcast_to(ctx, a[0], shape, {0});
    auto vocab = hal::broadcast_to(ctx, hal::iota(ctx, a[0].dtype(), shape[1]), shape, {1});
    return mpc::b2a(ctx, hal::equal(ctx, ids, vocab)).setDtype(dt, true);
  }
  if (name == "oram_read_aa" || name == "oram_read_ap") {
    int64_t n = a[1].shape()[0];
    bool pub = a[1].isPublic();
    auto selector = (pub ? hal::_oramonehot_sp(ctx, a[0], n)
                         : hal::_oramonehot_ss(ctx, a[0], n))
                        .value();
    selector = hal::reshape(ctx, selector, {1, n});
    std::vector<Value> rows;
    for (int64_t i = 0; i < shape[0]; ++i)
      rows.push_back((pub ? hal::_oramread_sp(ctx, selector, a[1], i)
                          : hal::_oramread_ss(ctx, selector, a[1], i))
                         .setDtype(dt, true));
    return rows.size() == 1 ? rows.front() : hal::concatenate(ctx, rows, 0);
  }
  if (name == "a2b") return mpc::a2b(ctx, a[0]).setDtype(dt, true);
  if (name == "round_div_pp") {
    auto lhs = hal::dump_public_as<int64_t>(ctx, a[0]);
    auto rhs = hal::dump_public_as<int64_t>(ctx, a[1]);
    std::vector<int64_t> result;
    result.reserve(lhs.size());
    auto d = rhs.begin();
    for (auto x : lhs)
      result.push_back(gpu_mpc::aby3::element(gpu_mpc::aby3::Binary::RoundedDiv, x, *d++));
    return hal::constant(ctx, PtBufferView(result.data(), PT_I64, shape, makeCompactStrides(shape)), dt);
  }
  if (name == "mul_a1b") {
    // A2B may allocate an FM64-wide BShare even for a proven bit.
    auto bit =
        mpc::cast_type_b(ctx, a[1], makeType<mpc::aby3::BShrTy>(PT_U8, 1));
    return mpc::mul_a1b(ctx, a[0], bit).setDtype(dt, true);
  }
  if (name == "matmul_aa")
    return mpc::mmul_aa(ctx, a[0], a[1]).setDtype(dt, true);
  if (name == "matmul_ap")
    return mpc::mmul_ap(ctx, a[0], a[1]).setDtype(dt, true);
  if (name == "trunc_a")
    return mpc::trunc_a(ctx, a[0],
                        op.getAttrOfType<mlir::IntegerAttr>("bits").getInt(),
                        op.getAttrOfType<mlir::BoolAttr>("positive").getValue()
                            ? SignType::Positive
                            : SignType::Unknown)
        .setDtype(dt, true);
  if (name == "lshift_b" || name == "rshift_b" || name == "arshift_b") {
    auto counts = hal::dump_public_as<int64_t>(ctx, a[1]);
    Sizes n(counts.begin(), counts.end());
    if (name == "lshift_b")
      return mpc::lshift_b(ctx, a[0], n).setDtype(dt, true);
    if (name == "rshift_b")
      return mpc::rshift_b(ctx, a[0], n).setDtype(dt, true);
    return mpc::arshift_b(ctx, a[0], n).setDtype(dt, true);
  }
  if (name == "public") {
    name = op.getAttrOfType<mlir::StringAttr>("semantic").getValue();
    if (name == "ring.add")
      name = "_add";
    else if (name == "ring.mul")
      name = "_mul";
    else if (name == "ring.and")
      name = "_and";
    else if (name == "ring.xor")
      name = "_xor";
    else if (name == "ring.trunc")
      name = "_trunc";
    else if (name == "ring.lshift")
      name = "_lshift";
    else if (name == "ring.rshift")
      name = "_rshift";
    else if (name == "ring.arshift")
      name = "_arshift";
  }
#define RING_UNARY(f) if (name == #f) return hal::f(ctx, a.at(0)).setDtype(dt, true)
#define RING_BINARY(f) if (name == #f) return hal::f(ctx, a.at(0), a.at(1)).setDtype(dt, true)
  RING_UNARY(_msb); RING_UNARY(_negate); RING_UNARY(_square); RING_UNARY(_not);
  RING_BINARY(_add); RING_BINARY(_and); RING_BINARY(_xor);
  RING_BINARY(_mul); RING_BINARY(_mmul);
#undef RING_UNARY
#undef RING_BINARY
  if (name.consume_front("public_")) {
    SPU_ENFORCE(std::all_of(a.begin(), a.end(), [](const Value& v) { return v.isPublic(); }));
#define PUBLIC_UNARY(f) if (name == #f) return hal::f_##f##_p(ctx, a[0])
#define PUBLIC_BINARY(f) if (name == #f) return hal::f_##f##_p(ctx, a[0], a[1])
    PUBLIC_UNARY(exp); PUBLIC_UNARY(log); PUBLIC_UNARY(sine); PUBLIC_UNARY(cosine);
    PUBLIC_UNARY(acos); PUBLIC_UNARY(asin); PUBLIC_UNARY(erf); PUBLIC_UNARY(reciprocal);
    PUBLIC_BINARY(atan2); PUBLIC_BINARY(div); PUBLIC_BINARY(pow);
#undef PUBLIC_UNARY
#undef PUBLIC_BINARY
    SPU_THROW("unknown public operation {}", name.str());
  }
  if (name == "real") return hal::real(ctx, a[0]);
  if (name == "imag") return hal::imag(ctx, a[0]);
  if (name == "complex") return hal::complex(ctx, a[0], a[1]);
  if (name == "reshape") return hal::reshape(ctx, a[0], shape);
  if (name == "transpose") return hal::transpose(ctx, a[0], dims("permutation"));
  if (name == "broadcast_to") return hal::broadcast_to(ctx, a[0], shape, dims("broadcast_dimensions"));
  if (name == "slice") return hal::slice(ctx, a[0], dims("start_indices"), dims("limit_indices"), dims("strides"));
  if (name == "_trunc") {
    auto bits = op.getAttrOfType<mlir::IntegerAttr>("bits").getInt();
    auto positive = op.getAttrOfType<mlir::BoolAttr>("positive").getValue();
    return hal::_trunc(ctx, a[0], bits, positive ? SignType::Positive : SignType::Unknown).setDtype(dt, true);
  }
  if (name == "_lshift" || name == "_arshift" || name == "_rshift") {
    Sizes bits;
    if (a.size() == 1) bits = dims("bits");
    else {
      auto counts = hal::dump_public_as<int64_t>(ctx, a[1]);
      bits.assign(counts.begin(), counts.end());
    }
    if (name == "_lshift") return hal::_lshift(ctx, a[0], bits).setDtype(dt, true);
    if (name == "_rshift") return hal::_rshift(ctx, a[0], bits).setDtype(dt, true);
    return hal::_arshift(ctx, a[0], bits).setDtype(dt, true);
  }
  if (name == "reverse") return hal::reverse(ctx, a[0], dims("dimensions"));
  if (name == "concatenate") return hal::concatenate(ctx, a, op.getAttrOfType<mlir::IntegerAttr>("dimension").getInt());
  if (name == "pad") return hal::pad(ctx, a[0], a[1], dims("edge_padding_low"), dims("edge_padding_high"), dims("interior_padding"));
  if (name == "bitcast") return hal::bitcast(ctx, a[0], dt);
  if (name == "iota") return hal::iota(ctx, dt, shape.at(0));
  if (name == "rng_uniform") return hal::rng_uniform(ctx, a[0], a[1], shape);
  if (name == "constant") {
    auto data = op.getAttrOfType<mlir::DenseElementsAttr>("value");
    if (dt == DT_I1) {
      std::unique_ptr<bool[]> bits(new bool[shape.numel()]);
      size_t index = 0;
      for (bool x : data.getValues<bool>()) bits[index++] = x;
      return hal::constant(ctx, PtBufferView(bits.get(), PT_I1, shape, makeCompactStrides(shape)), dt);
    }
    Shape stored = data.isSplat() ? Shape{} : shape;
    return hal::constant(ctx, PtBufferView(data.getRawData().data(), getDecodeType(dt),
                         stored, makeCompactStrides(stored)), dt, shape);
  }
  SPU_THROW("unsupported HAL test operation {}", name.str());
}

using Frame = llvm::DenseMap<mlir::Value, Value>;
using Values = std::vector<Value>;

Values runBlock(SPUContext* ctx, mlir::Block& block, Frame frame, const Values& params);

Values evaluate(SPUContext* ctx, mlir::Operation& op, const Frame& frame, const Values& a) {
  auto name = op.getName().getStringRef();
  auto run = [&](size_t region, const Values& inputs) {
    return runBlock(ctx, op.getRegion(region).front(), frame, inputs);
  };
  if (name == "hal.get_boolean_value") {
    SPU_ENFORCE(a[0].isPublic());
    return a;
  }
  if (name == "scf.if") return run(hal::getBooleanValue(ctx, a[0]) ? 0 : 1, {});
  if (name == "scf.while") {
    Values state = a;
    while (true) {
      auto condition = run(0, state);
      state.assign(condition.begin() + 1, condition.end());
      if (!hal::getBooleanValue(ctx, condition.front())) return state;
      state = run(1, state);
    }
  }
  if (name == "hal.permute") {
    auto dim = op.getAttrOfType<mlir::IntegerAttr>("dimension").getInt();
    return hal::permute(ctx, a, dim, [&](absl::Span<const Value> row) {
      return run(0, Values(row.begin(), row.end()));
    });
  }
  if (name == "hal.public_sort1d") {
    auto cmp = [&](absl::Span<const Value> row) {
      return run(0, Values(row.begin(), row.end())).at(0);
    };
    auto ret = op.getRegion(0).front().back().getOperand(0);
    auto vis = mlir::cast<mlir::RankedTensorType>(ret.getType()).getEncoding() ? VIS_SECRET : VIS_PUBLIC;
    SPU_ENFORCE(vis == VIS_PUBLIC);
    return hal::sort1d(ctx, a, cmp, vis, op.getAttrOfType<mlir::BoolAttr>("is_stable").getValue());
  }
  if (name == "hal.public_topk_1d") {
    SPU_ENFORCE(a[0].isPublic());
    auto k = op.getAttrOfType<mlir::IntegerAttr>("k").getInt();
    auto hi = op.getAttrOfType<mlir::IntegerAttr>("k_hi");
    bool largest = op.getAttrOfType<mlir::BoolAttr>("largest").getValue();
    return hal::topk_1d(ctx, a[0], largest ? hal::greater : hal::less,
                        {op.getNumResults() == 1, false, k, hi && hi.getInt() != -1 ? hi.getInt() : k});
  }
  if (name == "hal.dbg_print") {
    hal::dbg_print(ctx, a[0]);
    return {};
  }
  return {eval(ctx, op, a)};
}

Values runBlock(SPUContext* ctx, mlir::Block& block, Frame frame, const Values& params) {
  SPU_ENFORCE(params.size() == block.getNumArguments());
  for (auto arg : block.getArguments()) {
    const Value& value = params.at(arg.getArgNumber());
    if (auto type = mlir::dyn_cast<mlir::RankedTensorType>(arg.getType()))
      checkType(value, type);
    frame[arg] = value;
  }
  for (auto& op : block) {
    Values a;
    for (auto v : op.getOperands()) {
      SPU_ENFORCE(frame.count(v));
      a.push_back(frame.lookup(v));
    }
    auto name = op.getName().getStringRef();
    if (name == "func.return" || name == "scf.yield" || name == "scf.condition" ||
        name == "hal.yield") return a;
    auto values = evaluate(ctx, op, frame, a);
    SPU_ENFORCE(values.size() == op.getNumResults());
    for (auto r : op.getResults()) {
      auto& v = values[r.getResultNumber()];
      if (auto ty = mlir::dyn_cast<mlir::RankedTensorType>(r.getType())) checkType(v, ty);
      frame[r] = std::move(v);
    }
  }
  SPU_THROW("missing terminator in HAL IR");
}

// Run the generated module on exactly the same input shares as the reference.
void check(const char* pphlo, const char* hal_file, bool ties,
           std::string_view mode, const char* profile,
           const std::filesystem::path& inputs, double atol) {
  mlir::MLIRContext mlir_ctx;
  mlir_ctx
      .loadDialect<mlir::func::FuncDialect, mlir::scf::SCFDialect,
                   gpu_mpc::hal::HalDialect, mlir::spu::pphlo::PPHloDialect>();
  auto mod = mlir::parseSourceFile<mlir::ModuleOp>(hal_file, &mlir_ctx);
  SPU_ENFORCE(mod);
  auto protocol = gpu_mpc::Protocol::load(profile);
  SPU_ENFORCE(mlir::succeeded(gpu_mpc::verifyHal(*mod, protocol)));
  gpu_mpc::aby3::expandGelu(*mod, protocol);
  auto fn = mod->lookupSymbol<mlir::func::FuncOp>("main");
  SPU_ENFORCE(fn);
  auto& block = fn.getBody().front();
  RuntimeConfig config;
  config.set_protocol(ProtocolKind::ABY3);
  config.set_field(FieldType::FM64);
  config.set_fxp_fraction_bits(18);
  config.set_enable_type_checker(true);
  device::LocalIo io(3, config);
  ExecutableProto ref;
  std::ifstream input(pphlo);
  SPU_ENFORCE(input.good());
  ref.set_code(std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()));
  for (auto arg : block.getArguments()) {
    auto t = mlir::cast<mlir::RankedTensorType>(arg.getType());
    Shape shape(t.getShape());
    auto name = fmt::format("in{}", arg.getArgNumber());
    // Bounded integral values are exactly representable in fixed point.
    auto dt = dtype(t.getElementType());
    auto pt = getDecodeType(dt);
    if (mlir::isa<mlir::ComplexType>(t.getElementType()))
      pt = dt == DT_F32 ? PT_CF32 : PT_CF64;
    NdArrayRef storage(makePtType(pt), shape);
    for (int64_t i = 0; i < storage.numel(); ++i) {
      int value = ties ? 0 : ((i * 7 + arg.getArgNumber()) % 13) - 6;
      // A scalar may be a public slice origin. SPU's mixed-index fast path
      // requires nonnegative public coordinates before it creates its view.
      if (shape.ndim() == 0 && mlir::isa<mlir::IntegerType>(t.getElementType())) value = std::abs(value);
      if (pt == PT_CF32) storage.at<std::complex<float>>(i) = {float(value), float(-value)};
      else if (pt == PT_CF64) storage.at<std::complex<double>>(i) = {double(value), double(-value)};
      else if (pt == PT_I1) storage.at<bool>(i) = value > 0;
      else if (mode == "--bounded-math" && pt == PT_F32)
        storage.at<float>(i) = 0.625f + value / 32.0f;
      else if (mode == "--single-product" && pt == PT_F32) storage.at<float>(i) = value / 3.0f;
      else DISPATCH_ALL_PT_TYPES(pt, [&] { storage.at<ScalarT>(i) = static_cast<ScalarT>(value); });
    }
    if (!inputs.empty()) {
      std::ifstream file(inputs / (name + ".bin"), std::ios::binary);
      auto bytes = storage.numel() * storage.elsize();
      SPU_ENFORCE(file.read(static_cast<char*>(storage.data()), bytes) &&
                      file.peek() == EOF,
                  "invalid raw tensor {}", name);
    }
    io.InFeed(name, PtBufferView(storage.data(), pt, shape, storage.strides()),
              t.getEncoding() ? VIS_SECRET : VIS_PUBLIC);
    ref.add_input_names(name);
  }
  for (size_t i = 0; i < fn.getNumResults(); ++i) ref.add_output_names(fmt::format("ref{}", i));
  mpc::utils::simulate(3, [&](const auto& link) {
    auto ctx = kernel::test::makeSPUContext(config, link);
    auto* symbols = io.GetSymbolTable(link->Rank());
    device::pphlo::PPHloExecutor executor;
    device::execute(&executor, &ctx, ref, symbols);
    Values args;
    for (auto arg : block.getArguments())
      args.push_back(symbols->getVar(ref.input_names(arg.getArgNumber())));
    for (auto arg : block.getArguments()) {
      auto type = mlir::cast<mlir::RankedTensorType>(arg.getType());
      Value& value = args[arg.getArgNumber()];
      if (gpu_mpc::representation(type) == 'B' &&
          value.storage_type().isa<AShare>())
        value = mpc::a2b(&ctx, value).setDtype(value.dtype(), true);
      if (gpu_mpc::representation(type) == 'A' &&
          value.storage_type().isa<BShare>())
        value = mpc::b2a(&ctx, value).setDtype(value.dtype(), true);
      checkType(value, type);
    }
    auto results = runBlock(&ctx, block, Frame{}, args);
    for (size_t i = 0; i < results.size(); ++i) {
      const auto expected = symbols->getVar(ref.output_names(i));
      SPU_ENFORCE(results[i].dtype() == expected.dtype() && results[i].vtype() == expected.vtype());
      symbols->setVar(fmt::format("hal{}", i), results[i]);
    }
  });
  for (int i = 0; i < ref.output_names_size(); ++i) {
    auto a = io.OutFeed(ref.output_names(i));
    auto b = io.OutFeed(fmt::format("hal{}", i));
    SPU_ENFORCE(a.shape() == b.shape() && a.elsize() == b.elsize());
    if (!inputs.empty()) {
      NdArrayRef plain(a.eltype(), a.shape());
      std::ifstream file(inputs / ("out" + std::to_string(i) + ".bin"),
                         std::ios::binary);
      auto bytes = plain.numel() * plain.elsize();
      SPU_ENFORCE(file.read(static_cast<char*>(plain.data()), bytes) &&
                      file.peek() == EOF,
                  "invalid expected tensor {}", i);
      if (a.eltype().as<PtTy>()->pt_type() == PT_F32) {
        for (int64_t j = 0; j < a.numel(); ++j) {
          SPU_ENFORCE(std::abs(b.at<float>(j) - plain.at<float>(j)) <= atol &&
                          std::abs(a.at<float>(j) - plain.at<float>(j)) <= atol,
                      "output {}, element {}: HAL {}, PPHLO {}, expected {}, "
                      "tolerance {}",
                      i, j, b.at<float>(j), a.at<float>(j), plain.at<float>(j),
                      atol);
        }
      } else
        SPU_ENFORCE(std::memcmp(a.data(), plain.data(), bytes) == 0 &&
                    std::memcmp(b.data(), plain.data(), bytes) == 0);
    } else if (mode == "--uniform-unit") {
      // Fixture contract: a single uniform vector in [0, 1).
      SPU_ENFORCE(a.eltype().as<PtTy>()->pt_type() == PT_F32);
      for (int64_t j = 0; j < a.numel(); ++j) {
        SPU_ENFORCE(0 <= a.at<float>(j) && a.at<float>(j) < 1);
        SPU_ENFORCE(0 <= b.at<float>(j) && b.at<float>(j) < 1);
      }
    } else if (mode == "--bounded-math") {
      // This fixture supplies positive arguments in [7/16, 13/16].
      // Taylor exp amplifies an early probabilistic truncation over eight
      // squarings. The remaining operations have much smaller errors here.
      static constexpr int kUlpBounds[] = {1536, 16, 32, 32, 96, 96, 64, 64, 64,
                                           64, 128, 256, 64, 32};
      SPU_ENFORCE(ref.output_names_size() == std::size(kUlpBounds));
      SPU_ENFORCE(a.eltype().as<PtTy>()->pt_type() == PT_F32);
      for (int64_t j = 0; j < a.numel(); ++j) {
        auto av = a.at<float>(j);
        auto bv = b.at<float>(j);
        SPU_ENFORCE(std::abs(av - bv) <= std::ldexp(float(kUlpBounds[i]), -18),
                    "nonlinear result {}, element {}: {} vs {}", i, j, av, bv);
      }
    } else if (mode == "--single-product") {
      // Two independent probabilistic truncations of the same product
      // differ by at most one unit of the FM64 fixed-point encoding.
      SPU_ENFORCE(a.eltype().as<PtTy>()->pt_type() == PT_F32);
      for (int64_t j = 0; j < a.numel(); ++j)
        SPU_ENFORCE(std::abs(a.at<float>(j) - b.at<float>(j)) <= std::ldexp(1.0f, -18));
    } else {
      SPU_ENFORCE(std::memcmp(a.data(), b.data(), a.numel() * a.elsize()) == 0);
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  SPU_ENFORCE(
      argc >= 3,
      "usage: check pphlo.mlir hal.mlir [--protocol file] [comparison mode]");
  const char* profile = "";
  std::string_view mode;
  std::filesystem::path inputs;
  double atol = 0;
  for (int i = 3; i < argc; ++i) {
    std::string_view option = argv[i];
    if (option == "--protocol" && i + 1 < argc)
      profile = argv[++i];
    else if (option == "--inputs" && i + 1 < argc)
      inputs = argv[++i];
    else if (option == "--atol" && i + 1 < argc) {
      atol = std::stod(argv[++i]);
      SPU_ENFORCE(atol >= 0 && std::isfinite(atol));
    } else {
      SPU_ENFORCE(mode.empty() &&
                  (option == "--single-product" || option == "--uniform-unit" ||
                   option == "--bounded-math"));
      mode = option;
    }
  }
  check(argv[1], argv[2], false, mode, profile, inputs, atol);
  if (inputs.empty())
    check(argv[1], argv[2], true, mode, profile, inputs, atol);
}
