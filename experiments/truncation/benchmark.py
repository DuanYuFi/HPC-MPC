"""GPT-2 Large and isolated truncation comparisons. Run in a fresh results directory."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BATCHES = 22
WARMUP = 2
TARGET = (0, 2, 16590)


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def latency(times):
    formal = times[WARMUP:]
    return dict(p50_ms=float(np.median(formal)), p95_ms=float(np.percentile(formal, 95)))


@contextmanager
def sample_memory(path):
    # Match the original Large experiment's physical devices and 300 ms sampling.
    with path.open("w") as output:
        sampler = subprocess.Popen(["nvidia-smi", "-i", "0,1,2",
                                    "--query-gpu=index,memory.used", "--format=csv,noheader,nounits",
                                    "-lms", "300"], stdout=output)
        try:
            yield
        finally:
            sampler.terminate()
            sampler.wait()


def peaks(path):
    result = {}
    with path.open() as stream:
        for gpu, used in csv.reader(stream):
            result[gpu] = max(result.get(gpu, 0), int(used))
    if len(result) != 3:
        raise ValueError(f"incomplete GPU memory samples in {path}")
    return result


def plain(work):
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    from gpt2_model import GPT2, sample_batch

    torch.manual_seed(63)
    model = GPT2(layers=36, width=1280, heads=20).eval()
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, (torch.nn.Embedding, torch.nn.Linear)):
                torch.nn.init.normal_(layer.weight, std=0.02)
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.zeros_(layer.bias)
    host = model.state_dict()
    weights = work / "weights"
    weights.mkdir(exist_ok=True)
    for name, value in host.items():
        value.numpy().tofile(weights / (name + ".bin"))
    ids = [sample_batch(), torch.tensor([[50256, 1, 9, 9, 15, 7, 0, 42],
                                         [0, 5, 2, 6, 6, 31, 49, 50256]], dtype=torch.int32)]
    for i, x in enumerate(ids):
        folder = work / f"tokens{i}"
        folder.mkdir(exist_ok=True)
        x.numpy().tofile(folder / "input0.bin")
    model.cuda()
    copies = [(v, host[k]) for k, v in model.state_dict().items()]
    assert all(v.device.type == "cpu" for _, v in copies)
    x = torch.empty_like(ids[0], device="cuda")
    torch.cuda.synchronize()
    times = []
    with torch.inference_mode():
        for i in range(BATCHES):
            start = time.monotonic_ns()
            for dst, src in copies:
                dst.copy_(src, non_blocking=True)
            x.copy_(ids[i % 2], non_blocking=True)
            logits = model(x).cpu()
            times.append((time.monotonic_ns() - start) / 1e6)
            if i < 2:
                np.save(work / f"ref{i}.npy", logits.numpy())
    write(work / "plain.json", dict(times_ms=times, **latency(times), torch=str(torch.__version__),
                                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name()))


def replay(folder, plan, manifests):
    write(folder / "batches.json", manifests)
    subprocess.run([sys.executable, ROOT / "deploy/parties/local-run", plan, "--batch-manifest", folder / "batches.json",
                    "--timings", folder / "mpc.json", "--timeout", "1800"], check=True)
    batches = json.loads((folder / "mpc.json").read_text())["batches"]
    assert len(batches) == BATCHES
    for i, row in enumerate(batches):
        assert row["prg_blocks"] > 0 and row["prg_base"] == i * row["prg_blocks"]
    digest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in plan.glob("P*.mplan")}
    return dict(**latency([row["e2e_ms"] for row in batches]), sha256=digest,
                prg_blocks_per_batch=batches[0]["prg_blocks"])


def large(work, plan, label):
    folder = work / label
    folder.mkdir()
    manifest = [dict(p1_inputs="../weights", p2_inputs=f"../tokens{i % 2}", output=f"logits{i}.bin")
                for i in range(BATCHES)]
    samples = folder / "sampled-mib.csv"
    with sample_memory(samples):
        stats = replay(folder, plan, manifest)
    stats["sampled_peak_mib"] = peaks(samples)
    rows = []
    for i in range(BATCHES):
        ref = np.load(work / f"ref{i % 2}.npy")
        got = np.fromfile(folder / f"logits{i}.bin", np.float32).reshape(ref.shape)
        finite = np.isfinite(got) & np.isfinite(ref)
        diff = np.where(finite, np.abs(got.astype(np.float64) - ref), np.inf)
        coord = tuple(map(int, np.unravel_index(diff.argmax(), diff.shape)))
        rows.append(dict(batch=i, warmup=i < WARMUP, max_abs=float(diff[coord]), coordinate=coord,
                         reference=float(ref[coord]), actual=float(got[coord]), mae=float(diff.mean()),
                         top1=int((got.argmax(-1) == ref.argmax(-1)).sum()), positions=16,
                         nonfinite=int((~finite).sum()), passed=bool(diff[coord] <= 0.02),
                         above_002=int((diff > 0.02).sum()),
                         historical_coordinate=dict(reference=float(ref[TARGET]), actual=float(got[TARGET]))))
    write(folder / "validation.json", rows)
    reference = json.loads((work / "plain.json").read_text())
    stats.update(p50_ratio=stats["p50_ms"] / reference["p50_ms"],
                 passed=sum(row["passed"] for row in rows[WARMUP:]), formal=BATCHES - WARMUP)
    write(folder / "summary.json", stats)


def micro(work, opt, label):
    for width in (1280, 50257):
        folder = work / f"micro-{label}-{width}"
        folder.mkdir()
        t = f"tensor<2x8x{width}xi64, #hal.A>"
        hal = folder / "trunc.hal.mlir"
        hal.write_text('module attributes {hal.protocol = "aby3", hal.target = "FM64/fxp18", '
                       'hal.version = 2 : i64} {\n'
                       f'func.func @main(%x: {t} {{mpc.name = "x", mpc.owner = "P1"}}) -> {t} {{\n'
                       f'%y = "hal.trunc_a"(%x) {{bits = 18 : i64, positive = false}} : ({t}) -> {t}\n'
                       f'return %y : {t}\n}}\n}}\n')
        plan = folder / "trunc.mplan"
        subprocess.run([ROOT / "src/mc", hal, "-o", plan], check=True,
                       env=dict(os.environ, GPU_MPC_OPT=str(opt)))
        dump = subprocess.check_output([opt, hal, "--dump-aby3"], text=True)
        (folder / "graph.txt").write_text(dump)
        sizes = list(map(int, re.findall(r"send msg=\d+ P\d->P\d bytes=(\d+)", dump)))
        draws = set(re.findall(r"pair_random peer=P\d block=(\d+)", dump))
        x = np.random.default_rng(63).integers(-(1 << 35), 1 << 35, size=(2, 8, width), dtype=np.int64)
        x.tofile(folder / "x.bin")
        manifest = [dict(p1_inputs=".", p2_inputs=".", output=f"out{i}.bin") for i in range(BATCHES)]
        stats = replay(folder, plan, manifest)
        floor = x >> 18
        deviations = []
        for row in manifest:
            y = np.fromfile(folder / row["output"], np.int64).reshape(x.shape)
            deviations.append(int(((y < floor) | (y > floor + ((x & ((1 << 18)-1)) != 0))).sum()))
        stats.update(trunc_messages=len(sizes), trunc_bytes_per_element=sum(sizes)/x.size,
                     trunc_prg_blocks=len(draws) * ((x.size + 1)//2), shape=list(x.shape),
                     outside_adjacent_per_batch=deviations)
        write(folder / "summary.json", stats)
        if label == "new" and any(deviations):
            raise ValueError(f"TruncPrSp adjacent output violation in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plain", "large", "micro"])
    parser.add_argument("work", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--opt", type=Path)
    parser.add_argument("--label", choices=["new", "old"])
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    if args.mode == "plain":
        samples = work / "plain-sampled-mib.csv"
        with sample_memory(samples):
            plain(work)
        write(work / "plain-peak-mib.json", peaks(samples))
    elif args.mode == "large" and args.plan and args.label:
        large(work, args.plan.resolve(), args.label)
    elif args.mode == "micro" and args.opt and args.label:
        micro(work, args.opt.resolve(), args.label)
    else:
        parser.error("large requires --plan and --label, micro requires --opt and --label")
