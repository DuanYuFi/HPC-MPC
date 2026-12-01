"""Compile a Python MPC task with SPU's native frontend, without running the MPC VM."""

import runpy
from functools import partial, wraps

import numpy as np
from jax.tree_util import tree_map
from spu import CompilerOptions, ExecutableProto, Visibility
from spu.utils.distributed import SPU

from .spu_compiler import compile_call, compile_with_bindings


def compile_device(name, *, framework="torch", owners=None, bindings=None):
    if name == "SPU":
        def bind(fn, static_argnums=(), copts=None):
            options = CompilerOptions() if copts is None else copts
            if framework == "jax":
                bound = SPU.JaxFunction(None, fn, static_argnums, options)
            elif framework == "tensorflow":
                bound = SPU.TensorFlowFunction(None, fn, options)
            elif framework == "torch":
                bound = SPU.TorchFunction(None, fn, options)
            else:
                raise ValueError(f"Unknown SPU frontend: {framework!r}")
            if bindings is not None:
                return partial(compile_with_bindings, bound, owners, bindings)
            return partial(compile_call, bound)

        return bind

    def place(loader):
        def metadata(value):
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            array = np.asarray(value)
            obj = SPU.Object(None, (), array.shape, array.dtype, Visibility.VIS_SECRET)
            if owners is not None:
                owners[id(obj)] = name
            return obj

        @wraps(loader)
        def load(*args, **kwargs):
            return tree_map(metadata, loader(*args, **kwargs))

        return load

    return place


def compile_task(source, bindings=None):
    """Run a trusted task's program(device) and return the native PPHLO bytes."""
    task = runpy.run_path(str(source))
    if not callable(task.get("program")):
        raise ValueError("the Python task must define program(device)")
    device = partial(compile_device, framework=task.get("FRAMEWORK", "torch"),
                     owners={} if bindings is not None else None, bindings=bindings)
    executable = task["program"](device)
    if not isinstance(executable, ExecutableProto):
        raise ValueError("program(device) must return the executable from the SPU call")
    return executable.code
