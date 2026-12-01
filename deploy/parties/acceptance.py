"""Stage and validate the container MLP and full GPT-2 Small experiments."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from party_jobs import collect_timings, protocol_counters


def copy_inputs(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for tensor in source.glob("*.bin"):
        shutil.copyfile(tensor, dest / tensor.name)


def run(args):
    run = args.deployment.resolve()
    compose = ["docker", "compose", "-f", str(run / "compose.json")]
    subprocess.run([*compose, "up", "-d", "--pull", "never"], check=True)
    plain = args.plain.resolve()
    for n in (1, 2, 3):
        home = run / f"P{n}"
        for model in ("mlp", "gpt2"):
            shutil.copyfile(args.models / model / f"P{n}.mplan", home / "plan" / f"{model}.mplan")
        if n < 3:
            copy_inputs(args.models / f"P{n}", home / "inputs/mlp")
        if n == 1:
            copy_inputs(plain / "weights", home / "inputs/weights")
        if n == 2:
            for j in range(2):
                copy_inputs(plain / f"tokens{j}", home / f"inputs/tokens{j}")
        for model, count in (("mlp", 1), ("gpt2", 22)):
            rows = []
            for batch in range(count):
                row = {}
                if n < 3:
                    sub = "mlp" if model == "mlp" else ("weights" if n == 1 else f"tokens{batch%2}")
                    row["inputs"] = "/private/" + sub
                if n == 2:
                    row["output"] = f"/results/{model}-{batch}.bin"
                rows.append(row)
            (home / f"jobs/{model}.json").write_text(json.dumps(rows))

    for model in ("probe", "mlp", "gpt2"):
        with ExitStack() as stack:
            processes = []
            for n in (3, 1, 2):
                args_me = ["./me", "/plan/" + ("mlp" if model == "probe" else model) + ".mplan",
                           "--config", "/etc/parties.toml", "--timeout", "600"]
                if model == "probe":
                    args_me.append("--probe-links")
                else:
                    args_me.extend(["--batch-manifest", f"/jobs/{model}.json",
                                    "--timings", f"/results/{model}.timing"])
                log = stack.enter_context((run / f"{model}-P{n}.log").open("wb"))
                proc = subprocess.Popen([*compose, "exec", "-T", f"p{n}", *args_me],
                                        stdout=subprocess.PIPE, stderr=log)
                processes.append(proc)
                stack.callback(proc.wait)
                stack.callback(proc.terminate)
            for proc in processes:
                output, _ = proc.communicate()
                if proc.returncode or output:
                    raise RuntimeError(f"{model} failed; see {run}/{model}-P*.log")

    results = run / "P2/results"
    sys.path.insert(0, str(ROOT / "tests/mc"))
    from aby3_graph import mlp_reference
    ref, fixed, bound, fixed_bound = mlp_reference((args.models / "P1", args.models / "P2"))
    got = np.fromfile(results / "mlp-0.bin", np.float32).reshape(ref.shape)
    mlp_error = float(abs(got - ref).max())
    assert np.all(abs(got - ref) <= bound)
    assert np.all(abs(np.rint(got * (1 << 18)) - fixed) <= fixed_bound)
    files = [run / f"P{i}/results/gpt2.timing" for i in (1, 2, 3)]
    sessions = [list(map(int, p.read_text().splitlines()[0].split()[1:])) for p in files]
    timing = protocol_counters(collect_timings(files, min(s for s, _ in sessions),
                                               max(e for _, e in sessions), set()))
    records = timing["batches"]
    assert len(records) == 22
    refs = [np.load(plain / f"ref{i}.npy") for i in (0, 1)]
    for i, record in enumerate(records):
        ref = refs[i % 2]
        logits = np.fromfile(results / f"gpt2-{i}.bin", np.float32).reshape(ref.shape)
        record["max_abs_error"] = float(abs(logits - ref).max())
        assert record["max_abs_error"] <= 0.02
        assert record["prg_base"] == i * record["prg_blocks"]
    timing.update(batch_size=2, sequence_length=8, warmup=2, formal=20,
                  mlp_max_abs_error=mlp_error)
    (run / "measurements.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(f"Validated MLP and {len(records)} GPT-2 batches", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("deployment", "models", "plain"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
