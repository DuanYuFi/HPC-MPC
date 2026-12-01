"""Python entry points for the native GPU-MPC PPHLO compiler."""
import os
import shutil
import subprocess
from pathlib import Path


def compiler_path():
    if override := os.environ.get("GPU_MPC_OPT"):
        return override
    root = Path(__file__).resolve().parents[2]
    for candidate in (root / "bazel-bin/src/pphlo_to_hal/native/gpu-mpc-opt",
                      root / "build/hal-tools/gpu-mpc-opt"):
        if candidate.is_file():
            return str(candidate)
    return shutil.which("gpu-mpc-opt") or "gpu-mpc-opt"


def parser_command(path):
    return [compiler_path(), "--print-pphlo", str(path)]


def native_bytes(source, protocol, *options):
    command = [compiler_path(), *options, "-" if isinstance(source, bytes) else str(source)]
    if protocol is not None:
        command.extend(["--protocol", str(protocol)])
    try:
        result = subprocess.run(command, input=source if isinstance(source, bytes) else None,
                                capture_output=True, check=True)
    except FileNotFoundError as exc:
        raise ValueError(f"Native HAL compiler {command[0]!r} missing. Run bazel build //:gpu-mpc-opt.") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError(exc.stderr.decode(errors="replace").strip() or
                         f"gpu-mpc-opt exited with status {exc.returncode}") from exc
    return result.stdout


def _run(source, protocol, *options):
    return native_bytes(source, protocol, *options).decode()


def compile_pphlo(source: Path | bytes, protocol: Path | None = None) -> str:
    """Compile PPHLO bytes or a file using a JSON profile or built-in ABY3."""
    return _run(source, protocol)


def compile_generic(text, protocol=None):
    return compile_pphlo(text.encode() if isinstance(text, str) else text, protocol)


def lower_module(source, protocol=None):
    from jaxlib.mlir import ir
    return ir.Module.parse(compile_generic(str(source), protocol), context=source.context)


def verify_module(module, protocol=None):
    """Verify HAL text or an MLIR module against its target profile."""
    _run(str(module).encode(), protocol, "--verify-hal")
