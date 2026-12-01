"""Compile Python, PPHLO or HAL through any subsequent MPC compiler stage."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from pphlo_to_hal.compiler import native_bytes
from plan_set import publish_set


def input_stage(path):
    if path.suffix == ".py":
        return "pytorch"
    for suffix in ("pphlo", "hal"):
        if path.name.endswith(("." + suffix, "." + suffix + ".mlir")):
            return suffix
    if path.suffix == ".mlir":
        return native_bytes(path, None, "--input-stage").decode().strip()
    raise ValueError("unknown input extension; use -x pytorch, pphlo or hal")


def compile_source(source, language, target, protocol, supplement, plan_path=None):
    stages = ["pytorch", "pphlo", "hal", "plan"]
    if stages.index(target) <= stages.index(language):
        raise ValueError(f"cannot compile {language} to {target}")
    if target == "pphlo" and protocol:
        raise ValueError("--protocol applies when compiling HAL")
    bindings = []
    if language == "pytorch":
        os.environ.setdefault("PJRT_DEVICE", "CPU")
        # torch.export imports Inductor on Linux. The XLA/SPU export path
        # doesn't use its lazily submitted jobs or need its pre-forked pool.
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
        from pytorch_to_pphlo.compiler import compile_task
        source = compile_task(source, bindings)
        if bindings:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as temp:
                # The IR signature already carries shape/type. Placement is
                # independent of the dtypes supported by the CUDA executor.
                placement = [{k: arg[k] for k in ("position", "name", "owner")} for arg in bindings]
                json.dump({"arguments": placement}, temp)
                temp.flush()
                source = native_bytes(source, None, "--annotate-inputs", "--input-bindings", temp.name)
        elif target == "pphlo":
            source = native_bytes(source, None, "--annotate-inputs")
        language = "pphlo"
    flags = ["--input-bindings", str(supplement)] if supplement else []
    if target == "pphlo":
        return (native_bytes(source, None, "--annotate-inputs", *flags) if flags else source), bindings
    if language == "pphlo":
        source = native_bytes(source, protocol, *flags)
        flags = []
    if target == "hal":
        return source, bindings
    if plan_path is not None:
        flags.extend(["-o", str(plan_path)])
    return native_bytes(source, protocol, "--emit-plan", *flags), bindings


def publish(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "artifact"
        staged.write_bytes(contents)
        os.replace(staged, path)


def main():
    parser = argparse.ArgumentParser(prog="mc", description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("-x", choices=("pytorch", "pphlo", "hal"))
    parser.add_argument("--emit", choices=("pphlo", "hal", "plan"), default="plan")
    parser.add_argument("--protocol", help="MPC protocol name or capabilities JSON")
    parser.add_argument("--input-bindings", type=Path, help="supplement missing argument metadata")
    parser.add_argument("--external-inputs", action="store_true",
                        help="legacy external-owner mode (unsupported in this release)")
    parser.add_argument("--bindings", type=Path, help="also export a legacy binding manifest for Python → HAL")
    parser.add_argument("-o", type=Path, metavar="PATH")
    args = parser.parse_args()
    try:
        if args.external_inputs:
            raise ValueError("external-owner experiments require a compatible legacy compiler")
        source = args.input
        if not source.is_file():
            raise ValueError(f"input file not found: {source}")
        language = args.x or input_stage(source)
        stem = source.stem
        if source.suffix == ".mlir":
            stem = stem.removesuffix(".hal").removesuffix(".pphlo")
        extension = ".mplan" if args.emit == "plan" else f".{args.emit}.mlir"
        output = args.o or source.with_name(stem + extension)
        paths = [p.resolve() for p in (source, args.input_bindings, args.bindings, output) if p]
        existing = [(s.st_dev, s.st_ino) for s in (p.stat() for p in paths if p.exists())]
        if len(set(paths)) != len(paths) or len(set(existing)) != len(existing):
            raise ValueError("input and output paths must be distinct")
        if args.bindings and (language != "pytorch" or args.emit != "hal" or args.input_bindings):
            raise ValueError("--bindings exports Python → HAL metadata; use --input-bindings to import it")
        if args.input_bindings:
            manifest = json.loads(args.input_bindings.read_text())
            if not isinstance(manifest, dict):
                raise ValueError("invalid input binding manifest")
            if "hal_sha256" in manifest and (language != "hal" or
                    manifest["hal_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()):
                raise ValueError("binding manifest belongs to a different HAL module")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as directory:
            staged = Path(directory) / "artifact"
            raw_plan = Path(directory) / "plan" if args.emit == "plan" else None
            if raw_plan is not None:
                raw_plan.mkdir()
            code, bindings = compile_source(source, language, args.emit, args.protocol,
                                            args.input_bindings, raw_plan)
            if raw_plan is not None:
                publish_set(raw_plan, staged, output)
            else:
                staged.write_bytes(code)
                os.replace(staged, output)
        if args.bindings:
            manifest = dict(hal_sha256=hashlib.sha256(code).hexdigest(), arguments=bindings)
            publish(args.bindings, (json.dumps(manifest, indent=2) + "\n").encode())
    except (ImportError, OSError, ValueError) as exc:
        parser.exit(1, f"mc: {exc}\n")


if __name__ == "__main__":
    main()
