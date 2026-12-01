"""Expose the compilation stage of native SPU device functions without starting an MPC VM."""

import os

import numpy as np
from jax.tree_util import tree_leaves, tree_map
from spu.utils.distributed import SPU


def _torch_artifacts(bound, state_dict, *args, **kwargs):
    if bound.device is not None:
        state_dict = bound._place_state_dict(state_dict)
        args, kwargs = bound.device._place_arguments(*args, **kwargs)
    # The upstream compiler takes model state from its bound TorchFunction.
    fn = SPU.TorchFunction(bound.device, bound.pyfunc, bound.copts)
    fn.state_dict = state_dict
    return fn._compile_torch_func(fn.pyfunc, fn.copts, *args, **kwargs)


def _artifacts(bound, *args, **kwargs):
    if isinstance(bound, SPU.TorchFunction):
        return _torch_artifacts(bound, *args, **kwargs)
    if bound.device is not None:
        args, kwargs = bound.device._place_arguments(*args, **kwargs)
    if isinstance(bound, SPU.JaxFunction):
        return bound._compile_jax_func(bound.pyfunc, bound.static_argnums, bound.copts, *args, **kwargs)
    return bound._compile_tf_func(bound.pyfunc, bound.copts, *args, **kwargs)


def _specialize_stablehlo(text, constants):
    """Inline only positions explicitly tagged CONSTANT by Torch/XLA."""
    if not constants:
        return text.encode()
    from jax._src.interpreters.mlir import make_ir_context
    from jaxlib.mlir import ir
    from jaxlib.mlir.dialects import stablehlo

    with make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(text)
        fn = ir.SymbolTable(module.operation)["main"]
        block = fn.regions[0].blocks[0]
        types = ir.FunctionType(fn.attributes["function_type"].value)
        with ir.InsertionPoint.at_block_begin(block):
            for position, array in sorted(constants.items(), reverse=True):
                arg = block.arguments[position]
                t = ir.RankedTensorType(arg.type)
                if tuple(t.shape) != array.shape:
                    raise ValueError("Torch/XLA constant shape differs from its signature")
                data = np.ascontiguousarray(array)
                if data.dtype == np.bool_:
                    data = np.packbits(data.ravel(), bitorder="little")
                literal = stablehlo.ConstantOp(ir.DenseElementsAttr.get(data, type=t))
                arg.replace_all_uses_with(literal.result)
                block.erase_argument(position)
        # Argument attributes (e.g. frontend metadata) follow parameter order.
        if "arg_attrs" in fn.attributes:
            fn.attributes["arg_attrs"] = ir.ArrayAttr.get(
                [a for i, a in enumerate(fn.attributes["arg_attrs"]) if i not in constants])
        fn.attributes["function_type"] = ir.TypeAttr.get(
            ir.FunctionType.get([a.type for a in block.arguments], types.results))
        module.operation.verify()
        return str(module).encode()


def _export_torch(bound, state, *args, **kwargs):
    """SPU 0.9.3b0 torch_compile adapter preserving XLA input provenance."""
    import torch
    from torch_xla import stablehlo
    from torch_xla.stablehlo import VariableType
    from spu import api, spu_pb2

    def mock(obj):
        if isinstance(obj, SPU.Object):
            return torch.from_numpy(np.zeros(obj.shape, dtype=obj.dtype))
        return obj

    mock_args, mock_kwargs = tree_map(mock, (args, kwargs))
    exported = torch.export.export(bound.pyfunc, args=mock_args, kwargs=mock_kwargs)
    os.environ["PJRT_DEVICE"] = "CPU"
    os.unsetenv("XLA_FLAGS")  # Same CPU export environment as spu.utils.frontend.
    options = stablehlo.StableHLOExportOptions()
    options.override_tracing_arguments = tree_leaves((mock_args, mock_kwargs))
    shlo = stablehlo.exported_program_to_stablehlo(exported, options)
    method = shlo._name_to_stablehlo["forward"]
    user_inputs = tree_leaves((args, kwargs))
    ordered, constants = [], {}
    for position, location in enumerate(method.meta.input_locations):
        if location.type_ == VariableType.PARAMETER:
            ordered.append(state[location.name])
        elif location.type_ == VariableType.INPUT_ARG:
            ordered.append(user_inputs[location.position])
        elif location.type_ == VariableType.CONSTANT:
            constants[position] = np.asarray(shlo._bundle.additional_constants[location.position])
        else:
            raise ValueError(f"unknown Torch/XLA input location {location.type_}")
    source = spu_pb2.CompilationSource(
        ir_txt=_specialize_stablehlo(method.text, constants),
        ir_type=spu_pb2.SourceIRType.STABLEHLO,
        input_visibility=[obj.vtype if isinstance(obj, SPU.Object) else spu_pb2.VIS_PUBLIC
                          for obj in ordered])
    executable = spu_pb2.ExecutableProto(
        name=exported.module()._get_name(), code=api.compile(source, bound.copts),
        input_names=[f"in{i}" for i in range(len(ordered))],
        output_names=[f"out{i}" for i in range(len(exported.graph_signature.user_outputs))])
    return executable, ordered, method.meta.output_pytree_spec


def compile_with_bindings(bound, owners, bindings, *args, **kwargs):
    """Join the actual executable argument order to the original placement."""
    if isinstance(bound, SPU.TorchFunction) and bound.device is None:
        executable, ordered, _ = _export_torch(bound, *args, **kwargs)
    else:
        executable, ordered, _ = _artifacts(bound, *args, **kwargs)
    names = {}
    if isinstance(bound, SPU.TorchFunction):
        state, *args = args
        names.update((id(obj), name) for name, obj in state.items())
    for position, obj in enumerate(tree_leaves((args, kwargs))):
        names.setdefault(id(obj), f"input{position}")
    for position, obj in enumerate(ordered):
        if id(obj) in owners:
            bindings.append(dict(position=position, name=names[id(obj)], owner=owners[id(obj)],
                                 shape=list(obj.shape), dtype=str(obj.dtype)))
    return executable


def compile_call(bound, *args, **kwargs):
    return _artifacts(bound, *args, **kwargs)[0]
