// Recover composite operations emitted as arithmetic by the SPU frontend.
#include "src/pphlo_to_hal/native/Lowering.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace gpu_mpc {
using namespace lowering;
namespace {
bool validEmbedding(RankedTensorType ids, RankedTensorType table, RankedTensorType result) {
  return ids.hasStaticShape() && table.hasStaticShape() && result.hasStaticShape() &&
         representation(ids) == 'A' && representation(table) == 'A' &&
         representation(result) == 'A' && ids.getNumElements() > 0 &&
         (ids.getElementType().isInteger(32) || ids.getElementType().isInteger(64)) &&
         table.getRank() == 2 && table.getDimSize(0) > 0 && table.getDimSize(1) > 0 &&
         (table.getElementType().isF32() || table.getElementType().isInteger(64)) &&
         result.getElementType() == table.getElementType() &&
         result.getRank() == ids.getRank() + 1 &&
         result.getShape().drop_back() == ids.getShape() &&
         result.getShape().back() == table.getDimSize(1);
}

Value lowerOneHot(Lower &lower, Value x, Tensor out, DictionaryAttr attrs) {
  int64_t count = tensor(x).getNumElements(), depth = out.getShape().back();
  x = lower.reshape(x, {count});
  Tensor flat = Tensor::get({out.getNumElements()}, out.getElementType(), out.getEncoding());
  Value v;
  if (auto *kernel = lower.profile.find("pphlo.custom_call:gpu_mpc.one_hot",
                                        {x}, attrs, {flat})) {
    v = lower.invoke(*kernel, {x}, {flat}, attrs).front();
  } else {
    Shape rows{count, depth};
    Value ids = lower.reshape(lower.broadcast(x, rows, {0}), flat.getShape());
    Value vocab = lower.iota({depth}, dtype(x), 0);
    Value keys = lower.reshape(lower.broadcast(vocab, rows, {1}), flat.getShape());
    v = lower.equal(ids, keys);
  }
  return lower.reshape(v, out.getShape());
}

struct Match {
  Operation *root;
  llvm::SmallPtrSet<Operation *, 16> nodes;

  Operation *get(Value v, StringRef name) {
    Operation *op = v ? v.getDefiningOp() : nullptr;
    if (!op || op->getBlock() != root->getBlock() ||
        op->getName().getStringRef() != name)
      return nullptr;
    nodes.insert(op);
    return op;
  }
  Value operand(Value v, StringRef name, unsigned index) {
    auto *op = get(v, name);
    return op ? op->getOperand(index) : Value();
  }
  bool constant(Value v, float expected) {
    auto *op = get(v, "pphlo.constant");
    auto attr = op ? op->getAttrOfType<DenseFPElementsAttr>("value") : nullptr;
    return attr && attr.getElementType().isF32() && attr.isSplat() &&
           attr.getSplatValue<APFloat>().convertToFloat() == expected;
  }
  Value scaled(Value v, float scale) {
    auto *mul = get(v, "pphlo.multiply");
    if (mul && constant(mul->getOperand(1), scale))
      return mul->getOperand(0);
    return {};
  }
  Value gelu() {
    Value x = scaled(root->getOperand(0), .5f);
    auto *plus = get(root->getOperand(1), "pphlo.add");
    if (!x || x.getType() != root->getResult(0).getType() ||
        !convertType(x.getType()).getElementType().isF32() || !plus ||
        !constant(plus->getOperand(1), 1.f))
      return {};
    Value arg = operand(plus->getOperand(0), "pphlo.tanh", 0);
    auto *sum = get(scaled(arg, .797884583f), "pphlo.add");
    if (!sum || sum->getOperand(0) != x)
      return {};
    auto *cube = get(scaled(sum->getOperand(1), .044715f), "pphlo.multiply");
    if (!cube || cube->getOperand(0) != x)
      return {};
    auto *square = get(cube->getOperand(1), "pphlo.multiply");
    return square && square->getOperand(0) == x && square->getOperand(1) == x
               ? x
               : Value();
  }
  Value oneHot() {
    auto *ids = get(root->getOperand(0), "pphlo.broadcast");
    auto *classes = get(root->getOperand(1), "pphlo.broadcast");
    if (!ids || !classes)
      return {};
    auto *sequence = get(classes->getOperand(0), "pphlo.iota");
    if (!sequence)
      return {};
    auto x = ids->getOperand(0);
    auto in = convertType(x.getType()),
         out = convertType(root->getResult(0).getType());
    auto row = convertType(sequence->getResult(0).getType());
    auto axes = ids->getAttrOfType<DenseI64ArrayAttr>("broadcast_dimensions");
    auto last =
        classes->getAttrOfType<DenseI64ArrayAttr>("broadcast_dimensions");
    if (!isa<IntegerType>(in.getElementType()) || !axes || !last ||
        out.getRank() != in.getRank() + 1 || row.getRank() != 1 ||
        row.getElementType() != in.getElementType() ||
        out.getShape().drop_back() != in.getShape() ||
        row.getDimSize(0) != out.getShape().back() ||
        last.asArrayRef() != ArrayRef<int64_t>{in.getRank()} ||
        axes.size() != in.getRank())
      return {};
    for (int64_t i = 0; i < in.getRank(); ++i)
      if (axes[i] != i)
        return {};
    return x;
  }
  void replace(Value x, StringRef name) {
    // Insert before the first use in the matched expression, including when
    // SPU explicitly frees the original input before the final multiply.
    Operation *first = root;
    for (auto *op : nodes)
      if (llvm::is_contained(op->getOperands(), x) &&
          op->isBeforeInBlock(first))
        first = op;
    OpBuilder b(first);
    OperationState state(root->getLoc(), "pphlo.custom_call");
    state.addOperands(x);
    state.addTypes(root->getResultTypes());
    state.addAttribute("call_target_name", b.getStringAttr(name));
    if (name == "gpu_mpc.one_hot")
      state.addAttribute(
          "depth",
          b.getI64IntegerAttr(tensor(root->getResult(0)).getShape().back()));
    auto result = b.create(state)->getResult(0);
    root->getResult(0).replaceAllUsesWith(result);
    eraseMatched();
  }
  void eraseMatched() {
    nodes.insert(root);
    SmallVector<Operation *> ordered(nodes.begin(), nodes.end());
    llvm::sort(ordered, [](auto *a, auto *b) { return b->isBeforeInBlock(a); });
    for (auto *op : ordered) {
      Value value = op->getResult(0);
      if (!llvm::all_of(value.getUsers(), [](Operation *u) {
            return u->getName().getStringRef() == "pphlo.free";
          }))
        continue;
      while (!value.use_empty())
        (*value.getUsers().begin())->erase();
      op->erase();
    }
  }
};
// The exporter flattens the token axes into the left dimension of a dot,
// then restores those axes on the output. Check both reshapes before fusion.
void fuseEmbedding(Operation *dot) {
  Match match{dot, {}};
  Value selector = dot->getOperand(0);
  auto *weights = dot->getOperand(1).getDefiningOp();
  auto table = convertType(dot->getOperand(1).getType());
  if (table.getRank() != 2 || representation(table) != 'A' ||
      !(table.getElementType().isF32() || table.getElementType().isInteger(64)))
    return;
  Value flat = selector;
  if (auto *reshape = match.get(selector, "pphlo.reshape"))
    selector = reshape->getOperand(0);
  auto *hot = match.get(selector, "pphlo.custom_call");
  if (!hot || hot->getAttrOfType<StringAttr>("call_target_name").getValue() !=
                  "gpu_mpc.one_hot" || hot->getNumOperands() != 1)
    return;
  auto ids = hot->getOperand(0);
  auto in = convertType(ids.getType()), bits = convertType(selector.getType());
  int64_t n = table.getDimSize(0), d = table.getDimSize(1);
  auto depth = hot->getAttrOfType<IntegerAttr>("depth");
  if (representation(in) != 'A' ||
      !(in.getElementType().isInteger(32) || in.getElementType().isInteger(64)) ||
      !in.getNumElements() || n <= 0 || d <= 0 || !depth ||
      !depth.getType().isInteger(64) || depth.getInt() != n ||
      !bits.getElementType().isInteger(1) || representation(bits) != 'B' ||
      bits.getRank() != in.getRank() + 1 ||
      bits.getShape().drop_back() != in.getShape() || bits.getShape().back() != n ||
      tensor(flat).getShape() != ArrayRef<int64_t>{in.getNumElements(), n})
    return;
  auto dotOut = convertType(dot->getResult(0).getType());
  if (dotOut != withRep(Tensor::get({in.getNumElements(), d}, table.getElementType()), 'A'))
    return;
  Shape shape(in.getShape());
  shape.push_back(d);
  if (dotOut.getShape() != ArrayRef<int64_t>(shape)) {
    Operation *restore = nullptr;
    for (auto *user : dot->getResult(0).getUsers()) {
      if (user->getName().getStringRef() == "pphlo.free")
        continue;
      if (restore || user->getBlock() != dot->getBlock() ||
          user->getName().getStringRef() != "pphlo.reshape" ||
          tensor(user->getResult(0)).getShape() != ArrayRef<int64_t>(shape))
        return;
      restore = user;
    }
    if (!restore)
      return;
    match.nodes.insert(dot);
    match.root = restore;
  }
  // Keep the call at the old selector, provided the table dominates it.
  // If the table is computed later, advance the insertion point just past it.
  OpBuilder b(hot);
  if (weights && weights->getBlock() == dot->getBlock() &&
      hot->isBeforeInBlock(weights))
    b.setInsertionPointAfter(weights);
  OperationState state(dot->getLoc(), "pphlo.custom_call");
  state.addOperands({ids, dot->getOperand(1)});
  state.addTypes(match.root->getResultTypes());
  state.addAttribute("call_target_name", b.getStringAttr("gpu_mpc.embedding"));
  auto *call = b.create(state);
  // Recovering a longer composite can extend the lifetime of either operand.
  for (Value arg : call->getOperands())
    for (auto *user : llvm::make_early_inc_range(arg.getUsers()))
      if (user->getBlock() == call->getBlock() &&
          user->getName().getStringRef() == "pphlo.free" &&
          user->isBeforeInBlock(call))
        user->moveAfter(call);
  match.root->getResult(0).replaceAllUsesWith(call->getResult(0));
  match.eraseMatched();
}

} // namespace

void exposeComposites(ModuleOp module) {
  SmallVector<Operation *> roots;
  module.walk([&](Operation *op) {
    auto n = op->getName().getStringRef();
    if (n == "pphlo.equal" || n == "pphlo.multiply")
      roots.push_back(op);
  });
  // Earlier candidate roots have already been visited when a later match
  // consumes them.
  for (auto *op : roots) {
    Match m{op, {}};
    bool hot = op->getName().getStringRef() == "pphlo.equal";
    if (auto x = hot ? m.oneHot() : m.gelu())
      m.replace(x, hot ? "gpu_mpc.one_hot" : "gpu_mpc.gelu_tanh");
  }
  SmallVector<Operation *> dots;
  module.walk([&](Operation *op) {
    if (op->getName().getStringRef() == "pphlo.dot")
      dots.push_back(op);
  });
  for (auto *dot : dots)
    fuseEmbedding(dot);
}
Value Lower::composite(Operation &s, StringRef semantic, ValueRange args,
                       ArrayRef<Tensor> outs) {
  if (semantic == "pphlo.custom_call:gpu_mpc.embedding") {
    if (args.size() != 2 || outs.size() != 1 ||
        !validEmbedding(tensor(args[0]), tensor(args[1]), outs[0]))
      error("invalid embedding signature");
    auto ids = args[0], table = args[1];
    int64_t count = tensor(ids).getNumElements(), depth = tensor(table).getDimSize(0);
    Value flatIds = reshape(ids, {count});
    Tensor selectorType = withRep(Tensor::get({count, depth}, b.getI1Type()), 'A');
    Attrs attrs{{b.getNamedAttr("depth", b.getI64IntegerAttr(depth))}};
    auto dict = attrs.getDictionary(b.getContext());
    Value selector;
    if (auto *kernel = profile.find("ring.one_hot", flatIds, dict, {selectorType})) {
      selector = invoke(*kernel, flatIds, {selectorType}, dict).front();
    } else {
      attrs.set("call_target_name", b.getStringAttr("gpu_mpc.one_hot"));
      selector = lowerOneHot(*this, flatIds, withRep(selectorType, 'B'),
                             attrs.getDictionary(b.getContext()));
    }
    // Unscaled ring bits times encoded weights already have the weight's scale.
    return matrix(selector, table, outs[0]);
  }
  bool hot = semantic == "pphlo.custom_call:gpu_mpc.one_hot";
  if (args.size() != 1 || outs.size() != 1)
    error("expected one input and one output for " + semantic);
  auto x = args.front();
  auto in = tensor(x), out = outs.front();
  auto depth = s.getAttrOfType<IntegerAttr>("depth");
  if ((rep(x) == 'P') != (representation(out) == 'P'))
    error("invalid composite result visibility");
  if (hot) {
    if (!depth || !depth.getType().isInteger(64) || depth.getInt() < 0 ||
        !isa<IntegerType>(dtype(x)) || !out.getElementType().isInteger(1) ||
        out.getRank() != in.getRank() + 1 ||
        out.getShape().drop_back() != in.getShape() ||
        out.getShape().back() != depth.getInt())
      error("invalid one_hot depth or tensor type");
    return lowerOneHot(*this, x, out, s.getAttrDictionary());
  } else if (!dtype(x).isF32() || out.getShape() != in.getShape() ||
             out.getElementType() != dtype(x)) {
    error("invalid gelu_tanh tensor type");
  }
  int64_t count = in.getNumElements();
  x = reshape(x, {count});
  Tensor flat = Tensor::get({out.getNumElements()}, out.getElementType(),
                            out.getEncoding());
  Value v;
  if (auto *kernel =
          profile.find(semantic, {x}, s.getAttrDictionary(), {flat})) {
    v = invoke(*kernel, {x}, {flat}, s.getAttrDictionary()).front();
  } else {
    auto times = [&](Value a, Value b) { return product(a, b, dtype(x)); };
    Value half = times(x, literal(x, .5));
    Value cube = times(x, times(x, x));
    Value arg = times(add(x, times(cube, literal(x, .044715f))),
                      literal(x, .797884583f));
    v = times(half, add(trig(arg, "tanh"), literal(x, 1)));
  }
  return reshape(v, out.getShape());
}
} // namespace gpu_mpc
