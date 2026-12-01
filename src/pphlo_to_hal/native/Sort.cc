// Adapted from SPU's odd-even merge network. SPDX-License-Identifier:
// Apache-2.0.
#include "libspu/dialect/pphlo/IR/ops.h"
#include "src/pphlo_to_hal/native/Lowering.h"

namespace gpu_mpc::lowering {
Values Lower::sort(Operation &s, Values args, ArrayRef<Tensor> outs,
                   IRMapping &env, DictionaryAttr topK) {
  auto simple = dyn_cast<spu::pphlo::SimpleSortOp>(s);
  int64_t rank = tensor(args.front()).getRank();
  auto dim = s.getAttrOfType<IntegerAttr>("dimension");
  int64_t axis = dim ? dim.getInt() : -1;
  if (axis < 0)
    axis += rank;
  if (axis < 0 || axis >= rank)
    error("invalid sort axis");
  int64_t width = tensor(args.front()).getDimSize(axis);
  unsigned keys = simple ? simple.getNumKeys() : 1;
  bool desc = topK ? topK.getAs<BoolAttr>("largest").getValue()
                   : simple && simple.getSortDirection() ==
                                   spu::pphlo::SortDirection::DES;
  bool plain =
      (simple || topK)
          ? llvm::all_of(ValueRange(args).take_front(keys),
                         [](Value v) { return rep(v) == 'P'; })
          : representation(convertType(
                s.getRegion(0).front().back().getOperand(0).getType())) == 'P';
  bool stable = simple || (s.getAttrOfType<BoolAttr>("is_stable") &&
                           s.getAttrOfType<BoolAttr>("is_stable").getValue());

  auto compare = [&](Values values, bool tie) {
    if (!simple && !topK)
      return block(s.getRegion(0).front(), values, env,
                   tensor(values.front()).getShape())
          .front();
    Value result;
    if (tie)
      result = less(values[values.size() - 2], values.back());
    for (int k = keys - 1; k >= 0; --k) {
      Value x = values[2 * k], y = values[2 * k + 1];
      if (desc)
        std::swap(x, y);
      Value first = less(x, y);
      if (tie) {
        Value sx = msb(x), sy = msb(y);
        first = select(bits("xor", sx, sy, b.getI1Type()), sx, first);
      }
      result =
          result ? bitOr(first, bits("and", equal(x, y), result, b.getI1Type()))
                 : first;
    }
    return result;
  };

  auto rowSort = [&](Values row) {
    SmallVector<Type> rowTypes;
    for (Tensor t : outs)
      rowTypes.push_back(Tensor::get({t.getDimSize(axis)}, t.getElementType(),
                                     t.getEncoding()));
    if (topK && plain)
      return Values(
          op("public_topk_1d", row, rowTypes, Attrs(topK))->getResults());
    if (plain) {
      OperationState state(loc, "hal.public_sort1d");
      state.addOperands(row);
      state.addTypes(ValueRange(row).getTypes());
      state.addAttribute("is_stable", b.getBoolAttr(stable));
      state.addRegion();
      Operation *sort = b.create(state);
      OpBuilder::InsertionGuard guard(b);
      Block *body = b.createBlock(&sort->getRegion(0));
      for (Value v : row)
        for (int j = 0; j < 2; ++j)
          body->addArgument(withRep(Tensor::get({1}, dtype(v)), rep(v)), loc);
      op("yield", compare(Values(body->getArguments()), false), {});
      return Values(sort->getResults());
    }
    if (simple || (topK && outs.size() == 2))
      row.push_back(iota({width}, b.getI64Type(), 0));
    for (Value &v : row)
      if (rep(v) == 'P')
        v = share(v, 'A');
    SmallVector<Values> columns;
    for (Value v : row) {
      columns.emplace_back();
      for (int64_t i = 0; i < width; ++i)
        columns.back().push_back(section(v, 0, i, i + 1));
    }
    for (int64_t gap = 1; gap < width; gap *= 2)
      for (int64_t step = gap; step; step /= 2) {
        SmallVector<std::pair<int64_t, int64_t>> pairs;
        for (int64_t start = step % gap; start < width - step;
             start += 2 * step)
          for (int64_t i = start; i < std::min(start + step, width - step); ++i)
            if (i / (2 * gap) == (i + step) / (2 * gap))
              pairs.emplace_back(i, i + step);
        if (pairs.empty())
          continue;
        Values seq;
        for (auto &column : columns) {
          Values a, bv;
          for (auto [l, r] : pairs) {
            a.push_back(column[l]);
            bv.push_back(column[r]);
          }
          seq.push_back(cat(a, 0));
          seq.push_back(cat(bv, 0));
        }
        Value predicate = compare(seq, !!simple);
        for (size_t i = 0; i < columns.size(); ++i) {
          Value first = select(predicate, seq[2 * i], seq[2 * i + 1]);
          Value other = sub(add(seq[2 * i], seq[2 * i + 1]), first);
          for (size_t j = 0; j < pairs.size(); ++j) {
            auto [l, r] = pairs[j];
            columns[i][l] = section(first, 0, j, j + 1);
            columns[i][r] = section(other, 0, j, j + 1);
          }
        }
      }
    Values result;
    for (size_t i = 0; i < outs.size(); ++i) {
      Value v = width ? cat(columns[i], 0) : row[i];
      if (topK)
        v = section(v, 0, 0, outs[i].getDimSize(axis));
      result.push_back(v);
    }
    return result;
  };
  if (topK) {
    int64_t k = topK.getAs<IntegerAttr>("k").getInt();
    int64_t hi = topK.getAs<IntegerAttr>("k_hi")
                     ? topK.getAs<IntegerAttr>("k_hi").getInt()
                     : k;
    if (hi == -1)
      hi = k;
    if (k <= 0 || hi < k || hi > width || outs.front().getDimSize(axis) != hi)
      error("invalid Top-K bounds");
    if (rank == 1)
      return rowSort(args);
    int64_t count = tensor(args.front()).getNumElements() / width;
    Value matrix = reshape(args.front(), {count, width});
    SmallVector<Values> columns(outs.size());
    for (int64_t i = 0; i < count; ++i) {
      Values ordered =
          rowSort({reshape(section(matrix, 0, i, i + 1), {width})});
      for (size_t j = 0; j < ordered.size(); ++j)
        columns[j].push_back(reshape(ordered[j], {1, hi}));
    }
    Values result;
    for (auto [column, t] : llvm::zip(columns, outs))
      result.push_back(reshape(cat(column, 0), t.getShape()));
    return result;
  }
  if (rank == 1)
    return rowSort(args);
  OperationState state(loc, "hal.permute");
  state.addOperands(args);
  state.addTypes(SmallVector<Type>(outs));
  state.addAttribute("dimension", b.getI64IntegerAttr(axis));
  state.addRegion();
  Operation *permute = b.create(state);
  OpBuilder::InsertionGuard guard(b);
  Block *body = b.createBlock(&permute->getRegion(0));
  for (Value v : args)
    body->addArgument(withRep(Tensor::get({width}, dtype(v)), rep(v)), loc);
  Values sorted = rowSort(Values(body->getArguments()));
  for (auto [v, t] : llvm::zip(sorted, outs))
    v = share(v, representation(t));
  op("yield", sorted, {});
  return Values(permute->getResults());
}
} // namespace gpu_mpc::lowering
