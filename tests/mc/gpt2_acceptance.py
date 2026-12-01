"""Compile the two-layer GPT-2 on all three routes and compare two private batches."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from plan_acceptance import ROOT, compile_mc

sys.path.insert(0, str(ROOT / "src"))
from gpt2_model import GPT2


def digest(path):
    return [hashlib.sha256(p.read_bytes()).digest() for p in sorted(path.glob("P*.mplan"))]


def check(folder):
    source = folder / "gpt2_two_layers.py"
    source.write_text(
        'from gpt2_model import GPT2, program as compile_gpt2\n'
        'def program(device):\n'
        '    return compile_gpt2(device, model=GPT2(layers=2).eval())\n'
    )
    plan = source.with_suffix(".mplan")
    pp = source.with_suffix(".pphlo.mlir")
    hal = source.with_suffix(".hal.mlir")
    compile_mc(source)
    compile_mc(source, "--emit", "pphlo", "-o", pp)
    compile_mc(pp, "-o", folder / "pp.mplan")
    compile_mc(source, "--emit", "hal", "-o", hal)
    compile_mc(hal, "-o", folder / "hal.mplan")
    assert digest(plan) == digest(folder / "pp.mplan") == digest(folder / "hal.mplan")
    with torch.device("meta"):
        expected_weights = len(GPT2(layers=2).state_dict())
    assert pp.read_text().count('mpc.owner = "P1"') == expected_weights
    assert pp.read_text().count('mpc.owner = "P2"') == 1
    run_batches(folder, plan, layers=2)


def run_batches(folder, plan, layers):
    torch.manual_seed(63)
    model = GPT2(layers=layers).eval()
    # Use the GPT-2 initialization scale for this deterministic reference model.
    for module in model.modules():
        if isinstance(module, (torch.nn.Embedding, torch.nn.Linear)):
            torch.nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.zeros_(module.bias)
    weights = folder / "weights"
    weights.mkdir()
    for name, value in model.state_dict().items():
        value.numpy().tofile(weights / (name + ".bin"))
    batches, expected = [], []
    last = model.wte.num_embeddings - 1
    for index, ids in enumerate(([[last, 1, 9, 9, 15, 7, 0, 42], [0, 5, 2, 6, 6, 31, 49, last]],
                                 [[0, 1, 9, 9, last, 18, 21, 30], [0, 5, 2, 6, 0, 43, 37, 52]])):
        tokens = folder / f"tokens{index}"
        tokens.mkdir()
        np.asarray(ids, np.int32).tofile(tokens / "input0.bin")
        with torch.no_grad():
            expected.append(model(torch.tensor(ids, dtype=torch.int32)).numpy())
        batches.append(dict(p1_inputs=weights.name, p2_inputs=tokens.name,
                            output=f"logits{index}.bin"))
    manifest = folder / "batches.json"
    manifest.write_text(json.dumps(batches))
    metrics = folder / "metrics.json"
    subprocess.run([ROOT / "deploy/parties/local-run", plan, "--batch-manifest", manifest,
                    "--timings", metrics, "--timeout", "600"], check=True)
    rows = json.loads(metrics.read_text())["batches"]
    assert rows[0]["prg_base"] == 0 and rows[0]["prg_blocks"] == rows[1]["prg_base"] > 0
    for row in rows:
        print(f'PRG blocks [{row["prg_base"]}, {row["prg_base"] + row["prg_blocks"]})')
    for batch, ref in zip(batches, expected):
        logits = np.fromfile(folder / batch["output"], np.float32).reshape(ref.shape)
        print(f'{batch["output"]} max_abs_error={np.max(np.abs(logits-ref))}', flush=True)
        np.testing.assert_allclose(logits, ref, atol=0.02, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-plan", type=Path, help="run an already compiled 12-layer GPT-2 plan")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        if args.full_plan:
            run_batches(Path(work), args.full_plan.resolve(), layers=12)
        else:
            check(Path(work))
