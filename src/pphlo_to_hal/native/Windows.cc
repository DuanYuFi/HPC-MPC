#include "src/pphlo_to_hal/native/Lowering.h"

namespace gpu_mpc::lowering {
Values Lower::window(Operation &s, Values args, ArrayRef<Tensor> outs,
                     IRMapping &env) {
  bool argmax = s.getName().stripDialect() == "argmax",
       pool = s.getName().stripDialect() == "maxpool_scatter";
  auto win =
      s.getAttrOfType<DenseI64ArrayAttr>("window_dimensions").asArrayRef();
  auto stride = s.getAttrOfType<DenseI64ArrayAttr>("window_strides");
  Shape strides = stride ? Shape(stride.asArrayRef()) : Shape(win.size(), 1);
  if (auto dil = s.getAttrOfType<DenseI64ArrayAttr>("window_dilations");
      dil && llvm::any_of(dil.asArrayRef(), [](int64_t n) { return n != 1; }))
    error("unsupported dilated selection window");
  Shape grid(argmax ? outs.front().getShape() : tensor(args[1]).getShape());
  Shape maskShape(grid);
  maskShape.push_back(1);
  int64_t count =
      std::accumulate(win.begin(), win.end(), int64_t{1}, std::multiplies<>());
  if (!count)
    error("empty selection window");
  SmallVector<Shape> offsets;
  for (int64_t i = 0; i < count; ++i) {
    Shape coord(win.size());
    int64_t n = i;
    for (int d = win.size() - 1; d >= 0; --d) {
      coord[d] = n % win[d];
      n /= win[d];
    }
    offsets.push_back(coord);
  }
  auto tree = [&](SmallVector<Values> rows, auto combine,
                  bool adjacent = false) {
    SmallVector<Values> tails;
    while (rows.size() > 1) {
      size_t half = rows.size() / 2;
      if (rows.size() % 2)
        tails.push_back(rows.back());
      SmallVector<Values> next;
      for (size_t i = 0; i < half; ++i)
        next.push_back(combine(rows[adjacent ? 2 * i : i],
                               rows[adjacent ? 2 * i + 1 : i + half]));
      rows = std::move(next);
    }
    Values result = rows.front();
    for (const Values &tail : llvm::reverse(tails))
      result = combine(result, tail);
    return result;
  };
  Value mask = args.front();
  if (!pool) {
    SmallVector<Values> rows;
    for (int64_t i = 0; i < count; ++i) {
      Shape end(grid.size());
      for (size_t j = 0; j < end.size(); ++j)
        end[j] = offsets[i][j] + (grid[j] - 1) * strides[j] + 1;
      rows.push_back({slice(args.front(), offsets[i], end, strides),
                      literal(Tensor::get(grid, b.getI64Type()), i)});
    }
    auto choose = [&](const Values &a, const Values &rhs) {
      Value p = argmax
                    ? less(rhs[0], a[0])
                    : block(s.getRegion(0).front(), {a[0], rhs[0]}, env, grid)
                          .front();
      return Values{select(p, a[0], rhs[0]), select(p, a[1], rhs[1])};
    };
    Values best =
        tree(rows, choose, argmax && win == ArrayRef<int64_t>{1, 2, 2, 1});
    Values bits;
    for (int64_t i = 0; i < count; ++i)
      bits.push_back(reshape(equal(best[1], literal(best[1], i)), maskShape));
    mask = cat(bits, grid.size());
    if (argmax)
      return {best[0], mask};
  }
  Value source = args[1],
        seed = pool ? literal(Tensor::get({}, dtype(source)), 0) : args[2];
  SmallVector<Values> parts;
  for (int64_t i = 0; i < count; ++i) {
    Value bit = reshape(section(mask, grid.size(), i, i + 1), grid);
    Value selected = mul(source, bit, dtype(source));
    Shape high(win.size()), interior(win.size());
    for (size_t d = 0; d < win.size(); ++d) {
      high[d] = win[d] - offsets[i][d] - 1;
      interior[d] = strides[d] - 1;
    }
    char r = rep(selected) == 'P' ? rep(seed) : rep(selected);
    parts.push_back({one(
        "pad", {share(selected, r), share(seed, r)}, withRep(outs.front(), r),
        {b.getNamedAttr("edge_padding_low", b.getDenseI64ArrayAttr(offsets[i])),
         b.getNamedAttr("edge_padding_high", b.getDenseI64ArrayAttr(high)),
         b.getNamedAttr("interior_padding",
                        b.getDenseI64ArrayAttr(interior))})});
  }
  return tree(parts, [&](const Values &a, const Values &rhs) {
    return pool ? Values{add(a[0], rhs[0])}
                : block(s.getRegion(1).front(), {a[0], rhs[0]}, env,
                        outs.front().getShape());
  });
}
} // namespace gpu_mpc::lowering
