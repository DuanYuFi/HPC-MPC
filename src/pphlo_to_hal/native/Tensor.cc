// Adapted from SPU 0.9.3b0, Apache-2.0. See ../SPU-LICENSE.
#include "libspu/dialect/pphlo/IR/ops.h"
#include "src/pphlo_to_hal/native/Lowering.h"

namespace gpu_mpc::lowering {
Value Lower::clipIndex(Value index, int64_t limit) {
  Value zero = literal(tensor(index), 0), high = literal(tensor(index), limit);
  index = select(less(index, zero), zero, index);
  return select(less(high, index), high, index);
}

// At each axis multiplex the possible contiguous slices. The size of the
// remaining axes is unchanged, so the number of cases is additive over axes.
Value Lower::dynamicSlice(Value base, ValueRange indices, Tensor out) {
  for (size_t axis = 0; axis < indices.size(); ++axis) {
    int64_t size = out.getDimSize(axis),
            limit = tensor(base).getDimSize(axis) - size;
    if (limit < 0)
      error("invalid dynamic slice size");
    if (!limit)
      continue;
    Value index = clipIndex(indices[axis], limit);
    // Move the indexed axis to the front for the row-read kernel ABI.
    // The native instruction owns its transient ORAM selector.
    if (size > 0 && !isa<ComplexType>(dtype(base)) &&
        llvm::any_of(profile.capabilities, [&](const Capability &c) {
          return c.semantic == "ring.read_rows" && c.inputs[0] == rep(index) &&
                 c.inputs[1] == rep(base);
        })) {
      Shape perm(tensor(base).getRank());
      std::iota(perm.begin(), perm.end(), 0);
      std::swap(perm[0], perm[axis]);
      Value rows = axis ? transpose(base, perm) : base;
      Shape newShape(tensor(rows).getShape());
      int64_t n = newShape.front(), width = tensor(rows).getNumElements() / n;
      Value idx = reshape(index, {1}), db = reshape(rows, {n, width});
      auto attr = b.getDictionaryAttr(
          {b.getNamedAttr("rows", b.getI64IntegerAttr(size))});
      if (const auto *cap = profile.find("ring.read_rows", {idx, db}, attr)) {
        Value result = invoke(*cap, {idx, db},
                              {Tensor::get({size, width}, dtype(db))}, attr)
                           .front();
        newShape.front() = size;
        base = reshape(result, newShape);
        if (axis)
          base = transpose(base, perm);
        continue;
      }
    }
    Value selected = section(base, axis, 0, size);
    for (int64_t i = 1; i <= limit; ++i) {
      Value test = equal(index, literal(tensor(index), i));
      selected = select(test, section(base, axis, i, i + size), selected);
    }
    base = selected;
  }
  if (rep(base) == 'P' && representation(out) != 'P')
    base = share(base, representation(out));
  return base;
}

Values Lower::layout(Operation &s, Values args, ArrayRef<Tensor> outs) {
  Value x = args[0], w = args[1];
  auto t = outs.front();
  Shape a(tensor(x).getShape()), k(tensor(w).getShape());
  if (s.getName().stripDialect() == "dot_general") {
    auto dims = s.getAttrOfType<spu::pphlo::DotDimensionNumbersAttr>(
        "dot_dimension_numbers");
    if (!dims || dims.getLhsBatchingDimensions() != ArrayRef<int64_t>{0} ||
        dims.getRhsBatchingDimensions() != ArrayRef<int64_t>{0} ||
        dims.getLhsContractingDimensions() != ArrayRef<int64_t>{2} ||
        dims.getRhsContractingDimensions() != ArrayRef<int64_t>{1})
      error("unsupported dot_general axes");
    if (a.size() != 3 || k.size() != 3 || a[0] != k[0] || a[2] != k[1] || !a[0])
      error("expected normalized batched matrix multiply");
    Values rows;
    for (int64_t i = 0; i < a[0]; ++i) {
      Value lhs = reshape(section(x, 0, i, i + 1), {a[1], a[2]});
      Value rhs = reshape(section(w, 0, i, i + 1), {k[1], k[2]});
      Value row = matrix(
          lhs, rhs,
          Tensor::get({a[1], k[2]}, t.getElementType(), t.getEncoding()));
      rows.push_back(reshape(row, {1, a[1], k[2]}));
    }
    return {reshape(cat(rows, 0), t.getShape())};
  }
  if (a.size() != k.size() || (a.size() != 3 && a.size() != 4))
    error("expected NHWC convolution");
  auto stride = s.getAttrOfType<DenseI64ArrayAttr>("window_strides");
  Shape strides = stride ? Shape(stride.asArrayRef()) : Shape(a.size() - 2, 1);
  auto dims = s.getAttrOfType<spu::pphlo::ConvDimensionNumbersAttr>(
      "dimension_numbers");
  Shape spatial(a.size() - 2), kernelSpatial(a.size() - 2);
  std::iota(spatial.begin(), spatial.end(), 1);
  std::iota(kernelSpatial.begin(), kernelSpatial.end(), 0);
  if (!dims || dims.getInputBatchDimension() != 0 ||
      dims.getOutputBatchDimension() != 0 ||
      dims.getInputFeatureDimension() != a.size() - 1 ||
      dims.getOutputFeatureDimension() != a.size() - 1 ||
      dims.getKernelOutputFeatureDimension() != k.size() - 1 ||
      dims.getKernelInputFeatureDimension() != k.size() - 2 ||
      dims.getInputSpatialDimensions() != ArrayRef<int64_t>(spatial) ||
      dims.getOutputSpatialDimensions() != ArrayRef<int64_t>(spatial) ||
      dims.getKernelSpatialDimensions() != ArrayRef<int64_t>(kernelSpatial) ||
      strides.size() != spatial.size() ||
      llvm::any_of(strides, [](int64_t x) { return x <= 0; }))
    error("unsupported convolution dimensions or strides");
  if (a.size() == 3) {
    a.insert(a.begin() + 1, 1);
    k.insert(k.begin(), 1);
    strides.insert(strides.begin(), 1);
    x = reshape(x, a);
    w = reshape(w, k);
  }
  int64_t h = (a[1] - k[0]) / strides[0] + 1,
          width = (a[2] - k[1]) / strides[1] + 1;
  if (a[3] != k[2] || h <= 0 || width <= 0)
    error("invalid convolution shape");
  int64_t contract = k[0] * k[1] * k[2];
  Values windows;
  for (int64_t i = 0; i < h; ++i)
    for (int64_t j = 0; j < width; ++j) {
      int64_t r = i * strides[0], c = j * strides[1];
      Value win = slice(x, {0, r, c, 0}, {a[0], r + k[0], c + k[1], a[3]},
                        {1, 1, 1, 1});
      windows.push_back(reshape(win, {a[0], 1, contract}));
    }
  Value packed = reshape(cat(windows, 1), {a[0] * width * h, contract});
  return {matrix(packed, reshape(w, {contract, k[3]}), t)};
}
} // namespace gpu_mpc::lowering

namespace gpu_mpc::lowering {
Value Lower::iota(ArrayRef<int64_t> shape, Type dt, int axis) {
  if (auto c = dyn_cast<ComplexType>(dt)) {
    Value real = iota(shape, c.getElementType(), axis);
    return one("complex", {real, literal(real, 0)}, Tensor::get(shape, dt));
  }
  Value row = one("iota", {}, Tensor::get({shape[axis]}, dt));
  return shape.size() == 1 ? row : broadcast(row, shape, {axis});
}
Value Lower::updateSlice(Value base, Value update, ValueRange indices) {
  Shape shape(tensor(base).getShape()), window(tensor(update).getShape()),
      strides(shape.size());
  int64_t size = 1;
  Value origin = literal(Tensor::get({}, b.getI64Type()), 0);
  for (int d = shape.size() - 1; d >= 0; --d) {
    strides[d] = size;
    Value start =
        dtypeCast(clipIndex(indices[d], shape[d] - window[d]), b.getI64Type());
    origin = add(origin, mul(start, raw(start, size)));
    size *= shape[d];
  }
  Value dst = reshape(base, {size}),
        positions = iota({size}, b.getI64Type(), 0);
  int64_t items = tensor(update).getNumElements();
  Value vals = reshape(update, {items});
  for (int64_t j = 0; j < items; ++j) {
    int64_t pos = j, offset = 0;
    for (int d = shape.size() - 1; d >= 0; --d) {
      offset += (pos % window[d]) * strides[d];
      pos /= window[d];
    }
    Value match = equal(
        positions, broadcast(add(origin, raw(origin, offset)), {size}, {}));
    Value element = broadcast(section(vals, 0, j, j + 1), {size}, {0});
    dst = select(match, element, dst);
  }
  return reshape(dst, shape);
}
Value Lower::gather(Value base, Value indices, Tensor out,
                    DictionaryAttr attrs) {
  if (rep(indices) != 'P')
    error("spu.gather requires public indices");
  auto array = [&](StringRef key) {
    return attrs.getAs<DenseI64ArrayAttr>(key).asArrayRef();
  };
  auto dims = tensor(indices).getShape(), sizes = array("slice_sizes"),
       axes = array("start_index_map"),
       collapsed = array("collapsed_slice_dims"),
       offsets = array("offset_dims");
  int vector = attrs.getAs<IntegerAttr>("index_vector_dim").getInt();
  Shape outer, part, packed, perm;
  for (unsigned i = 0; i < dims.size(); ++i)
    if (i != vector)
      outer.push_back(dims[i]);
  for (unsigned i = 0; i < sizes.size(); ++i)
    if (!llvm::is_contained(collapsed, i))
      part.push_back(sizes[i]);
  int64_t count = std::accumulate(outer.begin(), outer.end(), int64_t{1},
                                  std::multiplies<>());
  if (!count)
    return share(literal(out, 0), representation(out));
  Values rows;
  for (int64_t i = 0; i < count; ++i) {
    Shape position(dims.size());
    int64_t n = i;
    for (int d = dims.size() - 1; d >= 0; --d)
      if (d != vector) {
        position[d] = n % dims[d];
        n /= dims[d];
      }
    Values starts(sizes.size(), literal(Tensor::get({}, dtype(indices)), 0));
    for (size_t j = 0; j < axes.size(); ++j) {
      if (vector < static_cast<int>(dims.size()))
        position[vector] = j;
      Shape end(position), step(dims.size(), 1);
      for (int64_t &v : end)
        ++v;
      starts[axes[j]] = reshape(slice(indices, position, end, step), {});
    }
    Value item = dynamicSlice(
        base, starts,
        Tensor::get(sizes, dtype(base), tensor(base).getEncoding()));
    Shape row{1};
    llvm::append_range(row, part);
    rows.push_back(reshape(item, row));
  }
  packed = outer;
  llvm::append_range(packed, part);
  int next = 0;
  for (int d = 0; d < out.getRank(); ++d) {
    auto pos = llvm::find(offsets, d);
    perm.push_back(pos == offsets.end()
                       ? next++
                       : outer.size() + std::distance(offsets.begin(), pos));
  }
  return transpose(reshape(cat(rows, 0), packed), perm);
}
} // namespace gpu_mpc::lowering
