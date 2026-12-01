// Adapted from SPU 0.9.3b0, Apache-2.0. See ../SPU-LICENSE.
#include "src/pphlo_to_hal/native/Lowering.h"

namespace gpu_mpc::lowering {
Values Lower::control(Operation &s, Values args, ArrayRef<Tensor> outs,
                      IRMapping &env) {
  bool loop = s.getName().stripDialect() == "while";
  if (!loop && rep(args.front()) != 'P') {
    Values lhs = block(s.getRegion(0).front(), {}, env);
    Values rhs = block(s.getRegion(1).front(), {}, env);
    Values results;
    for (auto [x, y] : llvm::zip(lhs, rhs))
      results.push_back(select(args.front(), x, y));
    return results;
  }
  auto condition = [&](Value p) {
    if (rep(p) != 'P' || tensor(p).getRank() != 0 || !dtype(p).isInteger(1))
      error("condition must be a public scalar predicate");
    return op("get_boolean_value", p, b.getI1Type())->getResult(0);
  };
  SmallVector<Type> types(outs);
  OperationState state(loc, loop ? "scf.while" : "scf.if");
  if (loop) {
    for (size_t i = 0; i < args.size(); ++i) {
      char dest = representation(outs[i]);
      if (dest != 'P' && rep(args[i]) != 'P')
        dest = rep(args[i]);
      args[i] = share(args[i], dest);
      types[i] = args[i].getType();
    }
    state.addOperands(args);
  } else
    state.addOperands(condition(args.front()));
  state.addTypes(types);
  state.addRegion();
  state.addRegion();
  Operation *created = b.create(state);
  for (unsigned i = 0; i < 2; ++i) {
    OpBuilder::InsertionGuard guard(b);
    Block *dest = b.createBlock(&created->getRegion(i));
    if (loop)
      for (Type t : types)
        dest->addArgument(t, loc);
    Values values = block(s.getRegion(i).front(), dest->getArguments(), env);
    if (loop && i == 0) {
      b.create<scf::ConditionOp>(loc, condition(values.front()),
                                 dest->getArguments());
    } else {
      for (auto [v, t] : llvm::zip(values, types))
        v = share(v, representation(t));
      b.create<scf::YieldOp>(loc, values);
    }
  }
  return Values(created->getResults());
}

Values Lower::reduce(Operation &s, Values args, ArrayRef<Tensor> outs,
                     IRMapping &env) {
  size_t count = outs.size();
  auto combine = [&](Values left, const Values &right,
                     ArrayRef<int64_t> batch) {
    llvm::append_range(left, right);
    return block(s.getRegion(0).front(), left, env, batch);
  };
  auto seeds = [&](ArrayRef<int64_t> shape) {
    Values result;
    for (Value v : ValueRange(args).drop_front(count))
      result.push_back(broadcast(v, shape, {}));
    return result;
  };
  if (s.getName().stripDialect() == "reduce_window") {
    auto dims =
        s.getAttrOfType<DenseI64ArrayAttr>("window_dimensions").asArrayRef();
    auto optional = [&](StringRef key) {
      auto a = s.getAttrOfType<DenseI64ArrayAttr>(key);
      return a ? Shape(a.asArrayRef()) : Shape(dims.size(), 1);
    };
    Shape stride = optional("window_strides"),
          dilation = optional("window_dilations");
    Shape grid(outs.front().getShape());
    SmallVector<Values> rows;
    int64_t total = std::accumulate(dims.begin(), dims.end(), int64_t{1},
                                    std::multiplies<>());
    for (int64_t pos = 0; pos < total; ++pos) {
      Shape start(dims.size()), end(dims.size());
      int64_t flat = pos;
      for (int j = dims.size() - 1; j >= 0; --j) {
        start[j] = (flat % dims[j]) * dilation[j];
        flat /= dims[j];
        end[j] = start[j] + (grid[j] - 1) * stride[j] + 1;
      }
      Values row;
      for (Value v : ValueRange(args).take_front(count))
        row.push_back(slice(v, start, end, stride));
      rows.push_back(row);
    }
    if (rows.empty())
      return seeds(grid);
    SmallVector<Values> tails;
    while (rows.size() > 1) {
      size_t half = rows.size() / 2;
      SmallVector<Values> next;
      for (size_t i = 0; i < half; ++i)
        next.push_back(combine(rows[i], rows[half + i], grid));
      if (rows.size() % 2)
        tails.push_back(rows.back());
      rows = std::move(next);
    }
    for (const auto &tail : llvm::reverse(tails))
      rows.front() = combine(rows.front(), tail, grid);
    if (llvm::any_of(dilation, [](int64_t d) { return d != 1; }))
      return combine(rows.front(), seeds(grid), grid);
    return rows.front();
  }
  auto axes = s.getAttrOfType<DenseI64ArrayAttr>("dimensions").asArrayRef();
  if (axes.empty())
    return Values(args.begin(), args.begin() + count);
  auto shape = tensor(args.front()).getShape();
  Shape perm, prefix, collapsed;
  int64_t length = 1;
  for (int64_t i = 0; i < static_cast<int64_t>(shape.size()); ++i)
    if (!llvm::is_contained(axes, i)) {
      perm.push_back(i);
      prefix.push_back(shape[i]);
    }
  for (int64_t i = 0; i < static_cast<int64_t>(shape.size()); ++i)
    if (llvm::is_contained(axes, i)) {
      perm.push_back(i);
      length *= shape[i];
    }
  if (!length)
    return seeds(prefix);
  collapsed = prefix;
  collapsed.push_back(length);
  Values values;
  for (Value v : ValueRange(args).take_front(count))
    values.push_back(reshape(transpose(v, perm), collapsed));
  SmallVector<Values> tails;
  auto part = [&](int64_t begin, int64_t end) {
    Values row;
    for (Value v : values)
      row.push_back(section(v, prefix.size(), begin, end));
    return row;
  };
  while (length > 1) {
    int64_t half = length / 2;
    if (length % 2)
      tails.push_back(part(2 * half, length));
    collapsed.back() = half;
    values = combine(part(0, half), part(half, 2 * half), collapsed);
    length = half;
  }
  collapsed.back() = 1;
  for (const auto &tail : llvm::reverse(tails))
    values = combine(values, tail, collapsed);
  if (llvm::is_contained(axes, 0))
    values = combine(values, seeds(collapsed), collapsed);
  for (Value &v : values)
    v = reshape(v, prefix);
  return values;
}
} // namespace gpu_mpc::lowering
