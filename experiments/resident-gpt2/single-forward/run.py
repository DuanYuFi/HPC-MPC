"""Benchmark a single GPT-2 forward with resident inputs and host-readable FP32 logits."""
import argparse
from contextlib import ExitStack
import hashlib
import ipaddress
import json
import os
from pathlib import Path
from runpy import run_path
import subprocess
import sys
import tempfile
import time
import tomllib

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from party_jobs import collect_timings
from plan_set import digest

REQUESTS = 22
WARMUP = 2
SHAPE = (2, 8, 50257)
SIZES = ("small", "medium", "large", "small-one-block")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def load_refs(data, shape=SHAPE):
    refs = [np.load(data / f"ref{i}.npy", allow_pickle=False) for i in range(2)]
    if any(x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all() for x in refs):
        raise ValueError(f"expected two finite FP32 {shape} reference tensors")
    if np.array_equal(*refs):
        raise ValueError("both token sets produced identical reference logits")
    return refs


def compare(x, ref):
    if x.shape != ref.shape or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("invalid FP32 logits")
    error = np.abs(x - ref)
    return dict(max_abs=float(error.max()), mae=float(error.mean()),
                top1=int(np.count_nonzero(x.argmax(-1) == ref.argmax(-1))))


def latency(rows):
    formal = [r["ms"] for r in rows[WARMUP:]]
    return dict(p50_ms=float(np.percentile(formal, 50)), p95_ms=float(np.percentile(formal, 95)))


def fixture_id(data):
    hashes = {}
    for folder in ("weights", "tokens0", "tokens1"):
        files = sorted((data / folder).glob("*.bin"))
        if not files:
            raise ValueError(f"missing {data / folder} fixture")
        for path in files:
            hashes[str(path.relative_to(data))] = digest(path).hex()
    for i in range(2):
        name = f"ref{i}.npy"
        hashes[name] = digest(data / name).hex()
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def plain(args):
    import torch
    refs = load_refs(args.data)
    source = (Path(__file__).with_name("one-block.py") if args.size == "small-one-block"
              else ROOT / "src" / f"gpt2-{args.size}.py")
    entry = run_path(str(args.model_source or source))
    model = entry["model_factory"]().eval()
    for name, tensor in model.state_dict().items():
        src = np.fromfile(args.data / "weights" / (name + ".bin"), np.float32)
        tensor.copy_(torch.from_numpy(src.reshape(tensor.shape)))
    torch.backends.cuda.matmul.allow_tf32 = False
    model.cuda()
    ids = [torch.from_numpy(np.fromfile(args.data / f"tokens{i}/input0.bin", np.int32))
           .reshape(2, 8).cuda() for i in range(2)]
    torch.cuda.synchronize()
    rows = []
    with torch.inference_mode():
        for i in range(REQUESTS):
            start = time.monotonic_ns()
            tokens = ids[i % 2]
            if args.embedding == "gather":
                pos = torch.arange(tokens.shape[1], device=tokens.device)
                future = pos[:, None] < pos[None, :]
                x = model.wte(tokens) + model.wpe.weight[:tokens.shape[1]]
                for block in model.h:
                    x = block(x, future)
                result = torch.nn.functional.linear(model.ln_f(x), model.wte.weight)
            else:
                result = model(tokens)
            logits = result.cpu().numpy()
            end = time.monotonic_ns()
            checks = compare(logits, refs[i % 2])
            if checks["max_abs"] > 0.0002:
                raise ValueError(f"plaintext batch {i} differs from reference: {checks}")
            rows.append(dict(request=i, token_set=i % 2, start_ns=start, logits_ready_ns=end,
                             ms=(end-start)/1e6, **checks))
    save(args.output, dict(model=args.size, embedding=args.embedding, batch_size=2, sequence_length=8,
                           warmup=WARMUP, formal=REQUESTS-WARMUP, shape=SHAPE, fixture_sha256=fixture_id(args.data),
                           gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                           batches=rows, **latency(rows)))


def share_tensor(source, arg, root, alternate):
    dtype = np.dtype(arg["dtype"])
    if dtype not in (np.float32, np.int32, np.int64):
        raise ValueError(f"unsupported input dtype {dtype}")
    count = int(np.prod(arg["shape"]))
    if source.stat().st_size != count * dtype.itemsize:
        raise ValueError(f"binding shape/dtype disagrees with {source}")
    slot = 2 * arg["position"]
    paths = [root / f"P{i+1}" / ("alternate" if alternate else "") for i in range(3)]
    with source.open("rb") as f, ExitStack() as stack:
        # Each component occurs in exactly two local party directories. Hard links avoid
        # writing the same bytes twice without exposing the third component to any party.
        files = []
        for rank, directory in enumerate(paths):
            directory.mkdir(exist_ok=True, parents=True)
            first = directory / f"{slot}.bin"
            files.append(stack.enter_context(first.open("xb")))
            peer = paths[(rank-1) % 3]
            peer.mkdir(exist_ok=True, parents=True)
            os.link(first, peer / f"{slot+1}.bin")
        for start in range(0, count, 1 << 20):
            values = np.fromfile(f, dtype, min(1 << 20, count-start))
            if dtype == np.float32:
                values = np.trunc(values.astype(np.float64) * (1 << 18)).astype(np.int64)
            encoded = values.astype(np.uint64)
            a, b = (np.frombuffer(os.urandom(encoded.nbytes), np.uint64) for _ in range(2))
            for stream, component in zip(files, (a, b, encoded-a-b)):
                component.tofile(stream)


def bindings(path):
    args = sorted(json.loads(path.read_text())["arguments"], key=lambda arg: arg["position"])
    if [arg["position"] for arg in args] != list(range(len(args))):
        raise ValueError("expected contiguous argument positions")
    if any(arg["owner"] not in ("P1", "P2") or Path(arg["name"]).name != arg["name"] for arg in args):
        raise ValueError("invalid owner or parameter name")
    tokens = [arg for arg in args if arg["owner"] == "P2"]
    if (len(tokens) != 1 or tokens[0]["shape"] != [2, 8] or tokens[0]["dtype"] != "int32"
            or tokens[0]["name"] != "input0"):
        raise ValueError("expected one private P2 int32 [2,8] token binding")
    return args


def prepare(args):
    fields = bindings(args.bindings)
    if args.shares.exists():
        raise FileExistsError(f"share set already exists: {args.shares}")
    args.shares.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.shares.parent) as tmp:
        root = Path(tmp) / "shares"
        for arg in fields:
            token = arg["owner"] == "P2"
            folders = ["tokens0", "tokens1"] if token else ["weights"]
            for i, folder in enumerate(folders):
                share_tensor(args.data / folder / (arg["name"] + ".bin"), arg, root, i == 1)
        save(root / "meta.json", dict(arguments=fields, fixture_sha256=fixture_id(args.data),
                                      reference_sha256=[digest(args.data / f"ref{i}.npy").hex() for i in range(2)]))
        root.rename(args.shares)


def mpc(args):
    shape = tuple(args.smoke_shape or SHAPE)
    refs = load_refs(args.data, shape)
    shares = json.loads((args.shares / "meta.json").read_text())
    baseline = json.loads(args.plain.read_text())
    if (shares["arguments"] != bindings(args.bindings) or baseline["fixture_sha256"] != shares["fixture_sha256"]
            or len(baseline["batches"]) != REQUESTS):
        raise ValueError("baseline, fixture, plan bindings and resident share set must match")
    if "reference_sha256" in shares:
        if shares["reference_sha256"] != [digest(args.data / f"ref{i}.npy").hex() for i in range(2)]:
            raise ValueError("reference logits differ from the fixture shared during preparation")
    elif baseline["fixture_sha256"] != fixture_id(args.data):
        raise ValueError("fixture differs from original share set")
    deployment = args.deployment.resolve()
    config = json.loads((deployment / "compose.json").read_text())
    if set(config["services"]) != {"p1", "p2", "p3"}:
        raise ValueError("expected a three-party Compose configuration")
    if sys.platform == "linux" and os.getuid() and all("user" not in s for s in config["services"].values()):
        # An unprivileged host account owns the result directories and workers drop all capabilities.
        uid, gid = os.getuid(), os.getgid()
        for service in config["services"].values():
            service["user"] = f"{uid}:{gid}"
        for volume in config.get("volumes", {}).values():
            opts = volume.get("driver_opts", {})
            if opts.get("type") == "tmpfs":
                opts["o"] = f"{opts['o']},uid={uid},gid={gid}"
    if args.internal_ipvlan_subnet:
        network = config["networks"]["default"]
        if not network.get("internal"):
            raise ValueError("expected an isolated internal network")
        cidr = str(ipaddress.ip_network(args.internal_ipvlan_subnet))
        network.update(driver="ipvlan", ipam={"config": [{"subnet": cidr}]})
    if not args.worker.is_file() or (args.launcher and not args.launcher.is_file()):
        raise ValueError("missing worker or launcher")
    build_file = Path(str(args.worker) + ".build.json")
    worker_hash = digest(args.worker).hex()
    build = None
    if build_file.exists():
        build = json.loads(build_file.read_text())
        family = "bitsliced" if args.aes.startswith("bitsliced") else "scalar"
        if build["worker_sha256"] != worker_hash or build["aes"] != family:
            raise ValueError("worker digest or AES implementation disagrees with its build record")
    elif not args.smoke_shape:
        raise ValueError(f"missing worker build record {build_file}; rebuild with build-worker.sh")
    run_id = hashlib.sha256(os.fsencode(args.output.resolve())).hexdigest()[:16]
    output_dir = args.output.parent.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / (args.output.stem + "-logs")
    log_dir.mkdir(exist_ok=True)
    timing = []
    hashes = {}
    for rank in (1, 2, 3):
        party = deployment / f"P{rank}"
        plan = args.plans / f"P{rank}.mplan"
        hashes[f"P{rank}"] = digest(plan).hex()
        service = config["services"][f"p{rank}"]
        mounts = service["volumes"]
        mounts.extend([f"{args.shares.resolve()}/P{rank}:/resident:ro",
                       f"{args.worker.resolve()}:/opt/gpu-mpc/build/me/plan-worker:ro",
                       f"{plan.resolve()}:/opt/resident-forward.mplan:ro"])
        if args.launcher:
            mounts.append(f"{args.launcher.resolve()}:/opt/gpu-mpc/src/me:ro")
        if rank == 2 and args.profile_bounds:
            (party / "plan/bounds.txt").touch(exist_ok=True)
            mounts.append(f"{args.profile_bounds.resolve()}:/plan/bounds.txt:ro")
            # A run-specific bind must start empty, even when rerunning a label.
            stages = log_dir / "stages.tsv"
            stages.write_bytes(b"")
            stages.chmod(0o666)
            (party / "results/stages.tsv").touch(exist_ok=True)
            mounts.append(f"{stages}:/results/stages.tsv")
        jobs = []
        for i in range(REQUESTS):
            job = {"inputs": "/private"} if rank <= 2 else {}
            if rank == 2:
                job["output"] = f"/results/{run_id}-{i}.bin"
            jobs.append(job)
        manifest = party / f"jobs/{run_id}.json"
        save(manifest, jobs)
        manifest.chmod(0o644)
        timing.append(party / f"results/{run_id}.timing")
    compose_file = log_dir / "compose.json"
    save(compose_file, config)
    compose = ["docker", "compose", "-p", "resident" + run_id, "-f", str(compose_file)]
    env_args = []
    for opt in args.worker_env:
        if "=" not in opt:
            raise ValueError("worker environment entries must be KEY=VALUE")
        env_args += ["-e", opt]
    try:
        subprocess.run(compose + ["up", "-d", "--pull", "never"], check=True)
        with ExitStack() as stack:
            sample = stack.enter_context((log_dir / "memory.csv").open("w"))
            query = ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"]
            subprocess.run(query, stdout=sample, check=True)
            sampler = subprocess.Popen([*query, "-lms", "200"], stdout=sample)
            stack.callback(sampler.wait)
            stack.callback(sampler.terminate)
            workers = []
            for rank in (1, 2, 3):
                log = stack.enter_context((log_dir / f"P{rank}.log").open("w"))
                cmd = compose + ["exec", "-T", *env_args, f"p{rank}", "./me", "/opt/resident-forward.mplan",
                                 "--config", "/etc/parties.toml", "--batch-manifest", f"/jobs/{run_id}.json",
                                 "--timings", f"/results/{run_id}.timing", "--timeout", str(args.timeout)]
                worker = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                workers.append(worker)
                stack.callback(worker.wait)
                stack.callback(worker.terminate)
            statuses = [worker.wait() for worker in workers]
            if any(statuses):
                raise RuntimeError(f"worker failure; logs in {log_dir}")
    finally:
        subprocess.run(compose + ["down", "--volumes"], check=True)
    if args.profile_bounds:
        boundaries = [line.split() for line in args.profile_bounds.read_text().splitlines()]
        labels = [name for _, name in sorted((int(index), name) for index, name in boundaries)][:-1]
        records = [line.split() for line in stages.read_text().splitlines()]
        if not labels or len(records) != len(labels) * REQUESTS:
            raise ValueError("missing or incomplete per-request profile intervals")
        for i, (request, label, duration) in enumerate(records):
            ms = float(duration)
            if (int(request) != i // len(labels) or label != labels[i % len(labels)]
                    or not np.isfinite(ms) or ms < 0):
                raise ValueError(f"invalid profile interval {i}")
    sessions = [list(map(int, p.read_text().splitlines()[0].split()[1:])) for p in timing]
    stats = collect_timings(timing, min(s for s, _ in sessions), max(e for _, e in sessions), set())
    rows = stats["batches"]
    if len(rows) != REQUESTS:
        raise ValueError("incomplete request series")
    edges = {(rank, peer) for rank in range(3) for peer in range(3) if rank != peer}
    if args.aes == "bitsliced":
        measured = {(e["src"], e["peer"]) for e in stats["mask_exchange"] if e["generated_blocks"] > 0}
        if measured != edges:
            raise ValueError("pairwise mask exchange was not enabled on all six directed links")
    if args.aes == "bitsliced-local":
        local = []
        for rank in (1, 2, 3):
            for line in (log_dir / f"P{rank}.log").read_text().splitlines():
                if line.startswith("resident_local_bitsliced "):
                    src, peer, blocks = map(int, line.split()[1:])
                    if src != rank - 1 or blocks <= 0:
                        raise ValueError(f"invalid local bitsliced mask record: {line}")
                    local.append(dict(src=src, peer=peer, blocks=blocks))
        if (stats["mask_exchange"] or len(local) != 6
                or {(r["src"], r["peer"]) for r in local} != edges):
            raise ValueError("expected six local bitsliced mask streams and zero exchanges")
        stats["local_bitsliced"] = local
    next_base = 0
    for i, row in enumerate(rows):
        windows = row["worker_host_windows_ns"]
        start, end = min(a for a, _ in windows), windows[1][1]
        if row["prg_blocks"] <= 0 or row["prg_base"] != next_base or end <= start:
            raise ValueError(f"invalid PRG interval or timer in batch {i}")
        next_base += row["prg_blocks"]
        path = deployment / f"P2/results/{run_id}-{i}.bin"
        logits = np.fromfile(path, np.float32).reshape(shape)
        checks = compare(logits, refs[i % 2])
        row.update(request=i, token_set=i % 2, host_start_ns=start, logits_ready_ns=end,
                   e2e_ms=(end-start)/1e6, ms=(end-start)/1e6, plain_ms=baseline["batches"][i]["ms"],
                   passed=checks["max_abs"] <= args.max_error, **checks)
    stats.update(latency(rows))
    parties = tomllib.loads((deployment / "parties.toml").read_text())
    device_ids = {parties[f"P{rank}"]["gpu"] for rank in (1, 2, 3)}
    peaks = {}
    for line in (log_dir / "memory.csv").read_text().splitlines():
        index, uuid, used = (field.strip() for field in line.split(","))
        if uuid in device_ids:
            peaks[index] = max(int(used), peaks.get(index, 0))
    if len(peaks) != 3:
        raise RuntimeError(f"missing GPU memory samples: {peaks}")
    stats.update(model=baseline["model"], aes=args.aes, batch_size=2, sequence_length=8,
                 warmup=WARMUP, formal=REQUESTS-WARMUP, shape=shape, smoke=bool(args.smoke_shape), peak_mib_by_gpu=peaks,
                 max_error_threshold=args.max_error, passed_formal=sum(r["passed"] for r in rows[WARMUP:]),
                 plain_p50_ms=baseline["p50_ms"], p50_ratio=stats["p50_ms"]/baseline["p50_ms"],
                 worker_sha256=worker_hash, worker_build=build, plan_sha256=hashes,
                 fixture_sha256=baseline["fixture_sha256"], worker_env=args.worker_env,
                 profiled=bool(args.profile_bounds), prg_prefetch=False)
    save(args.output, stats)
    if not args.allow_accuracy_failures and not all(r["passed"] for r in rows):
        raise ValueError(f"accuracy threshold exceeded; all request records saved to {args.output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    plain_cli = sub.add_parser("plain")
    plain_cli.add_argument("--size", choices=SIZES, required=True)
    plain_cli.add_argument("--model-source", type=Path)
    plain_cli.add_argument("--embedding", choices=["gather", "one-hot"], default="gather")
    prep_cli = sub.add_parser("prepare")
    mpc_cli = sub.add_parser("mpc")
    for parser in [plain_cli, prep_cli, mpc_cli]:
        parser.add_argument("--data", type=Path, required=True)
    for parser in [plain_cli, mpc_cli]:
        parser.add_argument("--output", type=Path, required=True)
    for parser in [prep_cli, mpc_cli]:
        for key in ["bindings", "shares"]:
            parser.add_argument("--" + key, type=Path, required=True)
    for key in ["plans", "plain", "worker", "deployment"]:
        mpc_cli.add_argument("--" + key, type=Path, required=True)
    mpc_cli.add_argument("--aes", choices=["scalar", "bitsliced", "bitsliced-local"], required=True)
    mpc_cli.add_argument("--smoke-shape", nargs=3, type=int, help="diagnostic model output shape")
    mpc_cli.add_argument("--internal-ipvlan-subnet", help="use a host-isolated ipvlan subnet in CIDR notation")
    mpc_cli.add_argument("--launcher", type=Path)
    mpc_cli.add_argument("--profile-bounds", type=Path)
    mpc_cli.add_argument("--allow-accuracy-failures", action="store_true")
    mpc_cli.add_argument("--max-error", type=float, default=0.02)
    mpc_cli.add_argument("--timeout", type=int, default=1800)
    mpc_cli.add_argument("--worker-env", action="append", default=[])
    args = cli.parse_args()
    {"plain": plain, "prepare": prepare, "mpc": mpc}[args.command](args)


if __name__ == "__main__":
    main()
