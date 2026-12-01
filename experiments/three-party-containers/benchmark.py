"""Run one compiled GPT-2 size in an existing three-party Compose deployment."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from party_jobs import collect_timings, protocol_counters


def run(args):
    deployment = args.deployment.resolve()
    size = args.size
    data = args.data
    refs = [np.load(data / f"ref{i}.npy") for i in range(2)]
    if any(ref.shape != (2, 8, 50257) for ref in refs):
        raise ValueError("expected two full GPT-2 references")

    compose = ["docker", "compose", "-f", str(deployment / "compose.json")]
    subprocess.run([*compose, "up", "-d", "--pull", "never"], check=True)
    hashes = {}
    timings = []
    for rank in range(1, 4):
        home = deployment / f"P{rank}"
        plan = args.plans / f"P{rank}.mplan"
        hashes[f"P{rank}"] = hashlib.sha256(plan.read_bytes()).hexdigest()
        shutil.copyfile(plan, home / f"plan/{size}.mplan")
        sources = {1: ["weights"], 2: ["tokens0", "tokens1"], 3: []}[rank]
        for source in sources:
            shutil.copytree(data / source, home / f"inputs/{size}/{source}", dirs_exist_ok=True)
        rows = []
        for i in range(22):
            row = {}
            if rank == 1:
                row["inputs"] = f"/private/{size}/weights"
            if rank == 2:
                row.update(inputs=f"/private/{size}/tokens{i%2}", output=f"/results/{size}-{i}.bin")
            rows.append(row)
        (home / f"jobs/{size}.json").write_text(json.dumps(rows))
        timings.append(home / f"results/{size}.timing")

    memory = deployment / f"{size}-memory.csv"
    with ExitStack() as stack:
        sampling = subprocess.Popen(["nvidia-smi", "--query-gpu=index,memory.used",
                                     "--format=csv,noheader,nounits", "-lms", "200"],
                                    stdout=stack.enter_context(memory.open("w")))
        stack.callback(sampling.wait)
        stack.callback(sampling.terminate)
        workers = []
        for rank in range(1, 4):
            log = stack.enter_context((deployment / f"{size}-P{rank}.log").open("wb"))
            proc = subprocess.Popen([*compose, "exec", "-T", f"p{rank}", "./me",
                                     f"/plan/{size}.mplan", "--config", "/etc/parties.toml",
                                     "--batch-manifest", f"/jobs/{size}.json", "--timings",
                                     f"/results/{size}.timing", "--timeout", "900"],
                                    stdout=log, stderr=subprocess.STDOUT)
            workers.append(proc)
            stack.callback(proc.wait)
            stack.callback(proc.terminate)
        if any(proc.wait() for proc in workers):
            raise RuntimeError(f"{size} worker failed, see {deployment}/{size}-P*.log")

    sessions = [list(map(int, p.read_text().splitlines()[0].split()[1:])) for p in timings]
    result = protocol_counters(collect_timings(timings, min(s for s, _ in sessions),
                                               max(e for _, e in sessions), set()))
    rows = result["batches"]
    if len(rows) != 22:
        raise RuntimeError("incomplete MPC batch measurements")
    for i, row in enumerate(rows):
        ref = refs[i % 2]
        path = deployment / f"P2/results/{size}-{i}.bin"
        logits = np.fromfile(path, np.float32).reshape(ref.shape)
        error = float(np.abs(logits - ref).max())
        if not error <= 0.02 or row["prg_base"] != i * row["prg_blocks"]:
            raise RuntimeError(f"validation failed for {size} batch {i}: error={error}")
        row.update(max_abs_error=error,
                   top1=int((logits.argmax(-1) == ref.argmax(-1)).sum()))
    samples = [line.split(",") for line in memory.read_text().splitlines() if "," in line]
    peak = max(int(mib) for index, mib in samples if int(index) in (0, 1, 2))
    result.update(model=size, batch_size=2, sequence_length=8, warmup=2, formal=20,
                  peak_mib=peak, plan_sha256=hashes)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", required=True, choices=("small", "medium", "large"))
    for key in ("deployment", "plans", "data", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
