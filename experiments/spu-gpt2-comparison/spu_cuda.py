"""Measure the SPU GPT-2 example with one CUDA-bound ABY3 process per GPU."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np

from benchmark import CHECKPOINT_SHA256, load_model, save_json


def wait_for_node(address, process):
    host, port = address.split(":")
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"node at {address} exited during startup")
        try:
            with socket.create_connection((host, int(port)), timeout=0.1):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"node at {address} did not start")


def stop(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def timed_spu_run(server, device_name, executable, args):
    from spu.utils.distributed_impl import builtin_spu_run

    runtime = server._locals[f"{device_name}-rt"]
    original = runtime.run

    def timed(program):
        start = time.monotonic_ns()
        result = original(program)
        print(f"SPU_VM_WINDOW {start} {time.monotonic_ns()}", flush=True)
        return result

    runtime.run = timed
    try:
        return builtin_spu_run(server, device_name, executable, args)
    finally:
        runtime.run = original


def make_runner(device, model, prompt, params, steps):
    import jax
    import jax.numpy as jnp
    from spu import CompilerOptions, Visibility
    from spu.utils import distributed as ppd, frontend

    def generate(input_ids, weights):
        for _ in range(steps):
            logits = model(input_ids=input_ids, params=weights).logits
            next_id = jnp.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            input_ids = jnp.concatenate((input_ids, next_id), axis=1)
        return input_ids, logits

    count = len(jax.tree_util.tree_leaves((prompt, params)))
    options = CompilerOptions()
    executable, tree = frontend.compile(
        frontend.Kind.JAX, generate, (prompt, params), {},
        [f"in{i}" for i in range(count)], [Visibility.VIS_SECRET] * count,
        lambda flat: [f"out{i}" for i in range(len(flat))], copts=options,
    )
    structure = jax.tree_util.tree_structure(tree)

    class PrecompiledGeneration(ppd.SPU.JaxFunction):
        def _compile_jax_func(self, fn, static_argnums, copts, *args, **kwargs):
            return executable, jax.tree_util.tree_leaves((args, kwargs)), structure

    return PrecompiledGeneration(device, generate, (), options), executable


def bench(args):
    import spu
    from spu.utils import distributed as ppd
    from spu.utils import distributed_impl

    args.output.mkdir(parents=True, exist_ok=True)
    template = args.config.read_text()
    config = json.loads(template)
    settings = config["devices"]["SPU"]["config"]["runtime_config"]
    settings.update(enable_pphlo_profile=False, enable_hal_profile=False,
                    max_concurrency=args.threads)
    config_path = args.output / "cluster.json"
    save_json(config_path, config)
    device_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"], text=True)
    available = {}
    for row in device_info.splitlines():
        index, uuid, name = (field.strip() for field in row.split(",", 2))
        available[int(index)] = (uuid, name)
    devices = [available[i] for i in args.gpus]
    if len(set(args.gpus)) != 3:
        raise ValueError("expected three distinct GPUs")
    model, params, _, prompt = load_model(args.work)
    with np.load(args.work / "plain-output.npz") as reference:
        expected_ids = reference["ids"][:, :7 + args.steps]
        expected_logits = reference["logits"] if args.steps == 10 else None
    logs = []
    with ExitStack() as stack:
        for rank, (node, address) in enumerate(config["nodes"].items()):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank][0] if rank < 3 else "",
                       JAX_PLATFORMS="cpu", OMP_NUM_THREADS=str(args.threads))
            env.pop("SPU_TRACE_ABY3_CUDA_MATMUL", None)
            if args.trace_cuda and rank < 3:
                env["SPU_TRACE_ABY3_CUDA_MATMUL"] = "1"
            log = args.output / f"node-{rank}.log"
            stdout = stack.enter_context(log.open("wb"))
            process = subprocess.Popen(
                [sys.executable, __file__, "--node", node, "--config", config_path],
                env=env, stdout=stdout, stderr=subprocess.STDOUT,
            )
            stack.callback(stop, process)
            logs.append(log)
            wait_for_node(address, process)

        ppd.init(config["nodes"], config["devices"])
        distributed_impl.builtin_spu_run = timed_spu_run
        print("Compiling SPU executable", flush=True)
        run, executable = make_runner(ppd.device("SPU"), model, prompt, params, args.steps)
        (args.output / "generate.pphlo.mlir").write_bytes(executable.code)

        # Match the example's separate input holders. Stage host buffers
        # before timing, then create and distribute new shares every batch.
        prompt_owner = ppd.device("P1")(lambda x: x)(prompt)
        weight_owner = ppd.device("P2")(lambda x: x)(params)
        rows = []
        for index in range(args.batches):
            start = time.monotonic_ns()
            ids, logits = ppd.get(run(prompt_owner, weight_owner))
            elapsed = (time.monotonic_ns() - start) / 1e6
            if ids.shape != expected_ids.shape or logits.shape != (1, 6 + args.steps, 50257):
                raise ValueError(f"unexpected output shapes {ids.shape}, {logits.shape}")
            if not np.isfinite(logits).all():
                raise ValueError("non-finite SPU logits")
            row = dict(e2e_ms=elapsed, ids=ids[0].tolist(),
                       new_token_matches=int((ids[:, 7:] == expected_ids[:, 7:]).sum()))
            if expected_logits is not None and np.array_equal(ids[:, :-1], expected_ids[:, :-1]):
                diff = np.abs(logits - expected_logits)
                row.update(max_abs_logit_error=float(diff.max()), mean_abs_logit_error=float(diff.mean()))
            rows.append(row)
            save_json(args.output / "samples.json", rows)
            print(f"Batch {index + 1}/{args.batches}: {elapsed / 1000:.3f}s, "
                  f"{row['new_token_matches']}/{args.steps} new tokens match", flush=True)

    rank_logs = [log.read_text(errors="replace").splitlines() for log in logs[:3]]
    cuda_calls = [sum(line.startswith("SPU_ABY3_CUDA_MATMUL ") for line in lines)
                  for lines in rank_logs]
    if args.trace_cuda and not all(cuda_calls):
        raise RuntimeError(f"CUDA matrix multiply did not run on every rank: {cuda_calls}")
    vm_windows = [[tuple(map(int, line.split()[1:])) for line in lines
                   if line.startswith("SPU_VM_WINDOW ")] for lines in rank_logs]
    if any(len(windows) != len(rows) for windows in vm_windows):
        raise RuntimeError("missing SPU VM timing records")
    for row, windows in zip(rows, zip(*vm_windows)):
        start, end = zip(*windows)
        row["vm_ms"] = (max(end) - min(start)) / 1e6
        row["rank_vm_windows_ns"] = windows
    save_json(args.output / "run.json", dict(
        spu_version=spu.__version__, gpu_indices=args.gpus, gpus=[name for _, name in devices],
        steps=args.steps, checkpoint_sha256=CHECKPOINT_SHA256, runtime_config=settings,
        cuda_calls=cuda_calls if args.trace_cuda else None, samples=rows,
    ))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--node")
    cli.add_argument("--work", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--gpus", nargs=3, type=int, default=[0, 1, 2])
    cli.add_argument("--steps", type=int, default=10, choices=range(1, 11))
    cli.add_argument("--batches", type=int, default=22)
    cli.add_argument("--threads", type=int, default=16)
    cli.add_argument("--trace-cuda", action="store_true")
    args = cli.parse_args()
    if args.node:
        from spu.utils import distributed as ppd

        ppd.RPC.serve(args.node, json.loads(args.config.read_text())["nodes"])
    else:
        if not args.work or not args.output or args.batches < 1 or args.threads < 1:
            cli.error("provide --work and --output and positive --batches and --threads")
        bench(args)


if __name__ == "__main__":
    main()
