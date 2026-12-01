"""Paired host-to-host FP32 benchmark. All timings exclude file I/O and validation."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/mc"))
from aby3_graph import check_logits, mlp_inputs, mlp_reference, save, session


def plain(cases):
    from first_example import TwoLayerMLP
    model = TwoLayerMLP().eval()
    params = [torch.from_numpy(np.fromfile(cases[0][0] / (k+".bin"), np.float32).reshape(tuple(p.shape)))
              for k, p in model.named_parameters()]
    xs = [torch.from_numpy(np.fromfile(p2 / "input0.bin", np.float32).reshape(128, 784)) for _, p2 in cases]
    refs = [mlp_reference(c)[0] for c in cases]
    model.cuda()
    device_params = list(model.parameters())
    x = torch.empty_like(xs[0], device="cuda")
    samples = []
    with torch.inference_mode():
        for i in range(250):
            j = i % len(cases)
            start = time.monotonic_ns()
            for p, cpu in zip(device_params, params):
                p.copy_(cpu, non_blocking=True)
            x.copy_(xs[j], non_blocking=True)
            logits = model(x).cpu()
            end = time.monotonic_ns()
            np.testing.assert_allclose(logits.numpy(), refs[j], atol=1e-5)
            if i >= 50:
                samples.append((end-start)/1e6)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "build/graph-benchmark")
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=args.artifacts)).resolve()
    print(work, flush=True)
    cases = mlp_inputs(work)[:2]
    results = {"plain": plain(cases)}
    results["graph"] = []
    for run in range(4):
        folder = work / f"graph-{run}"
        batches = [cases[i % 2] for i in range(23)]
        report = session(args.model_dir.resolve() / "logits", folder, batches)
        check_logits(folder, batches)
        results["graph"].extend(row["e2e_ms"] for row in report["batches"][2:22])
        signals = report["signals"]
    stats = {k: dict(n=len(v), p50_ms=float(np.median(v)), p95_ms=float(np.percentile(v, 95)))
             for k, v in results.items()}
    summary = dict(batch_size=128, visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   topology=subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True),
                   mpc_sessions=4, warmup=2, measured=20, drain=1, plain_warmup=50,
                   plain_measured=200, signals=signals, stats=stats, samples_ms=results)
    save(work / "benchmark.json", summary)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
