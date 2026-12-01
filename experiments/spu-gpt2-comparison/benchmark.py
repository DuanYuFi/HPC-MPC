"""Benchmark the SPU example's Flax generation and compare GPU-MPC outputs."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

PROMPT = "I enjoy walking with my cute dog"
CHECKPOINT_SHA256 = "192e8257ae9e8f796f764630f4a488a6a16d1461762d62b49ef7405df951a283"
ROOT = Path(__file__).resolve().parents[2]


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_model(work):
    import jax
    from transformers import AutoTokenizer, FlaxGPT2LMHeadModel

    checkpoint = work / "checkpoint"
    with (checkpoint / "flax_model.msgpack").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("unexpected GPT-2 Flax checkpoint hash")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    prompt = np.asarray([tokenizer.encode(PROMPT)], dtype=np.int32)
    if prompt.shape != (1, 7):
        raise ValueError(f"unexpected prompt shape: {prompt.shape}")
    with jax.default_device(jax.devices("cpu")[0]):
        model, params = FlaxGPT2LMHeadModel.from_pretrained(
            checkpoint, local_files_only=True, _do_init=False
        )
        params = jax.tree_util.tree_map(np.asarray, params)
    return model, params, tokenizer, prompt


def write_mpc_inputs(work, params, prompt):
    from flax.traverse_util import flatten_dict

    weights = work / "weights"
    weights.mkdir(exist_ok=True)
    tokens = work / "tokens"
    tokens.mkdir(exist_ok=True)
    prompt.tofile(tokens / "input0.bin")
    # Flax GPT-2's Conv1D stores (out, in), like GPU-MPC's torch.Linear.
    flat = flatten_dict(params["transformer"])
    if flat[("h", "0", "attn", "c_attn", "kernel")].shape != (2304, 768):
        raise ValueError("unexpected Flax Conv1D weight layout")
    for keys, value in flat.items():
        field = {"kernel": "weight", "embedding": "weight", "scale": "weight",
                 "bias": "bias"}[keys[-1]]
        value.astype(np.float32, copy=False).tofile(weights / (".".join((*keys[:-1], field)) + ".bin"))


def plain(work, count, *, fixture_only=False):
    import flax
    import jax
    import jax.numpy as jnp
    import transformers

    (gpu,) = jax.devices("gpu")
    model, weights, tokenizer, prompt = load_model(work)
    write_mpc_inputs(work, weights, prompt)
    times = []
    for _ in range(1 if fixture_only else count):
        if not fixture_only:
            begin = time.monotonic_ns()
        params = jax.device_put(weights, gpu)
        ids = jax.device_put(prompt, gpu)
        for _ in range(10):
            logits = model(input_ids=ids, params=params).logits
            next_id = jnp.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            ids = jnp.concatenate((ids, next_id), axis=1)
        host_ids, host_logits = jax.device_get((ids, logits))
        if not fixture_only:
            times.append((time.monotonic_ns() - begin) / 1e6)
    if host_ids.shape != (1, 17) or host_logits.shape != (1, 16, 50257):
        raise ValueError("unexpected generation outputs")
    np.savez(work / "plain-output.npz", ids=host_ids, logits=host_logits)
    if fixture_only:
        return
    save_json(work / "plain.json", dict(
        times_ms=times, gpu=gpu.device_kind, jax=jax.__version__,
        flax=flax.__version__, transformers=transformers.__version__,
        prompt_ids=prompt[0].tolist(), ids=host_ids[0].tolist(),
        text=tokenizer.decode(host_ids[0], skip_special_tokens=True),
        checkpoint_sha256=CHECKPOINT_SHA256,
    ))


def mpc(work, count):
    manifest = work / "batches.json"
    jobs = [dict(p1_inputs="weights", p2_inputs="tokens", output=f"output-{i}.bin")
            for i in range(count)]
    save_json(manifest, jobs)
    stats = work / "mpc.json"
    subprocess.run([ROOT / "deploy/parties/local-run", work / "generate.mplan",
                    "--batch-manifest", manifest, "--timings", stats, "--timeout", "1200",
                    "--trace-dir", work / "worker-logs"], check=True)
    with np.load(work / "plain-output.npz") as file:
        expected_ids, expected_logits = file["ids"][0], file["logits"]
    checks = []
    for job in jobs:
        packed = np.fromfile(work / job["output"], dtype=np.float32)
        ids, logits = packed[:17], packed[17:].reshape(expected_logits.shape)
        valid_ids = (np.isfinite(ids) & (ids == np.trunc(ids)) &
                     (ids >= 0) & (ids < 50257))
        equal = ids == expected_ids
        row = dict(ids=[int(n) if valid else None for n, valid in zip(ids, valid_ids)],
                   new_token_matches=int(equal[7:].sum()), finite_logits=bool(np.isfinite(logits).all()))
        if equal[:-1].all() and row["finite_logits"]:
            diff = np.abs(logits - expected_logits)
            row.update(max_abs_logit_error=float(diff.max()), mean_abs_logit_error=float(diff.mean()))
        checks.append(row)
    save_json(work / "validation.json", checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fixture", "plain", "mpc", "prepare"))
    cli.add_argument("work", type=Path)
    cli.add_argument("--batches", type=int, default=22)
    args = cli.parse_args()
    if args.batches < 1:
        cli.error("--batches must be positive")
    work = args.work.resolve()
    if args.mode == "prepare":
        _, params, _, prompt = load_model(work)
        write_mpc_inputs(work, params, prompt)
    elif args.mode == "mpc":
        mpc(work, args.batches)
    else:
        plain(work, args.batches, fixture_only=args.mode == "fixture")
