"""Offline plaintext FM64 diagnostic for the two public synthetic GPT-2 batches."""
import argparse
from collections import Counter
import json
from pathlib import Path

from jax._src.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir
import numpy as np


def encode(x):
    if not np.issubdtype(x.dtype, np.floating):
        return x.astype(np.uint64)
    scaled = x.astype(np.float64) * (1 << 18)
    limit = 1 << 62
    words = np.nan_to_num(scaled, nan=0).clip(-limit, limit).astype(np.int64)
    return np.where(scaled >= limit, np.int64(limit - 1), words).view(np.uint64)


BINARY = {
    "ring.add": np.add, "ring.mul": np.multiply, "ring.and": np.bitwise_and,
    "ring.xor": np.bitwise_xor, "ring.rshift": np.right_shift, "ring.lshift": np.left_shift,
    "mul_aa": np.multiply, "mul_ap": np.multiply, "mul_a1b": np.multiply,
    "add_aa": np.add, "add_ap": np.add, "and_bb": np.bitwise_and, "and_bp": np.bitwise_and,
    "xor_bb": np.bitwise_xor, "xor_bp": np.bitwise_xor, "rshift_b": np.right_shift,
    "lshift_b": np.left_shift, "matmul_aa": np.matmul,
}


def evaluate(op, inputs, rng, ranges, index):
    name = op.name.removeprefix("hal.")
    attrs = op.attributes
    shape = tuple(ir.RankedTensorType(op.result.type).shape)
    if name == "public":
        name = ir.StringAttr(attrs["semantic"]).value
    if name in BINARY:
        return BINARY[name](*inputs)
    if name == "equal_aa":
        return np.equal(*inputs).astype(np.uint64)
    if name == "constant":
        value = ir.DenseElementsAttr(attrs["value"])
        if value.is_splat:
            scalar = value.get_splat_value()
            scalar = ir.FloatAttr(scalar).value if ir.FloatAttr.isinstance(scalar) else ir.IntegerAttr(scalar).value
            if str(ir.RankedTensorType(op.result.type).element_type) == "i1":
                scalar = int(bool(scalar))
            return np.broadcast_to(encode(np.asarray(scalar)), shape)
        return encode(np.asarray(value))
    if name == "iota":
        return np.arange(shape[0], dtype=np.uint64)
    x = inputs[0]
    if name in ("p2a", "a2b", "b2a", "bitcast", "reshape"):
        return x.reshape(shape)
    if name == "msb_a2b":
        return x >> np.uint64(63)
    if name == "trunc_a" or name == "ring.trunc":
        bits = ir.IntegerAttr(attrs["bits"]).value
        raw = x.view(np.int64)
        floor = raw >> np.int64(bits)
        if name == "ring.trunc":
            return floor.view(np.uint64)
        violation = (raw < -(1 << 62)) | (raw >= 1 << 62)
        count = int(violation.sum())
        ranges.append(dict(op=index, location=str(op.location), bits=bits, shape=shape,
                           minimum=int(raw.min()), maximum=int(raw.max()), outside=count,
                           first_outside=(list(map(int, np.unravel_index(violation.argmax(), shape)))
                                          if count else None)))
        low = np.uint64((1 << bits) - 1)
        # A seeded public rounding trajectory, independent of production keys.
        uniform = rng.bit_generator.random_raw(shape) & low
        return (floor + ((x & low) > uniform)).view(np.uint64)
    if name == "concatenate":
        return np.concatenate(inputs, axis=ir.IntegerAttr(attrs["dimension"]).value)
    def axes(key):
        return list(ir.DenseI64ArrayAttr(attrs[key]))
    if name == "transpose":
        return x.transpose(axes("permutation"))
    if name == "slice":
        return x[tuple(slice(*s) for s in zip(axes("start_indices"), axes("limit_indices"),
                                               axes("strides")))]
    if name == "broadcast_to":
        dims = axes("broadcast_dimensions") or list(range(len(shape) - x.ndim, len(shape)))
        broadcast = [1] * len(shape)
        for i, d in enumerate(dims):
            broadcast[d] = x.shape[i]
        return np.broadcast_to(x.transpose(np.argsort(dims)).reshape(broadcast), shape)
    raise ValueError(f"unsupported diagnostic operation {name} at {op.location}")


def run(block, bindings, data, batch):
    values = {}
    for arg, binding in zip(block.arguments, bindings, strict=True):
        root = data / ("weights" if binding["owner"] == "P1" else f"tokens{batch}")
        raw = np.memmap(root / (binding["name"] + ".bin"), dtype=binding["dtype"],
                        mode="r", shape=tuple(binding["shape"]))
        values[arg] = encode(raw)
    uses = Counter(v for op in block.operations for v in op.operands)
    ranges = []
    rng = np.random.default_rng(63 + batch)
    for i, item in enumerate(block.operations):
        op = item.operation
        inputs = [values[v] for v in op.operands]
        if op.name == "func.return":
            ref = np.load(data / f"ref{batch}.npy")
            logits = inputs[0].view(np.int64).astype(np.float64).reshape(ref.shape) / (1 << 18)
            return dict(batch=batch, seed=63 + batch, max_logit_error=float(abs(logits - ref).max()),
                        truncations=ranges)
        values[op.result] = evaluate(op, inputs, rng, ranges, i)
        for v in op.operands:
            uses[v] -= 1
            if not uses[v]:
                del values[v]
    raise ValueError("missing HAL return")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("hal", "bindings", "data", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with make_ir_context() as ctx:
        ctx.allow_unregistered_dialects = True
        # The native MLIR printer stores registered HAL op properties inside
        # <{...}>. The diagnostic JAX context loads HAL as an unknown dialect,
        # so present those same properties as ordinary operation attributes.
        source = args.hal.read_text().replace(" <{value = ", " {value = ").replace("}> : ()", "} : ()")
        module = ir.Module.parse(source)
        main, = module.body.operations
        bindings = json.loads(args.bindings.read_text())["arguments"]
        for batch in range(2):
            report = run(main.body.blocks[0], bindings, args.data, batch)
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"ranges{batch}.json").write_text(json.dumps(report) + "\n")
