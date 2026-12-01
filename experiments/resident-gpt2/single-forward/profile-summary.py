"""Validate stock and event sessions, then summarize per-request category sums in ms."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median, quantiles


def read(path):
    return json.loads(path.read_text())


def quant(rows):
    if len(rows) < 2 or any(not math.isfinite(x) for x in rows):
        raise ValueError("expected at least two finite latency observations")
    return {"p50": median(rows), "p95": quantiles(rows, n=100, method="inclusive")[94]}


def aggregate(rows):
    if any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError("operator categories differ between requests")
    return {name: quant([r[name] for r in rows]) for name in rows[0]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("mapping", "stock", "events", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--plain", type=Path, help="corresponding profile-plain.py output")
    args = cli.parse_args()
    mapping, stock, event = (read(p) for p in (args.mapping, args.stock, args.events))
    equal_keys = ["plan_sha256", "fixture_sha256", "model", "aes", "worker_env", "prg_prefetch",
                  "routing", "mask_exchange", "signals", "batch_size", "sequence_length", "shape"]
    if any(stock[k] != event[k] for k in equal_keys) or stock["profiled"] or not event["profiled"]:
        raise ValueError("expected matched stock and P2 event sessions")
    if (stock["worker_sha256"] == event["worker_sha256"] or
            stock["worker_build"]["mask_header_sha256"] != event["worker_build"]["mask_header_sha256"]):
        raise ValueError("inconsistent instrumented/stock worker builds")
    bounds_file = args.mapping.parent / "bounds.txt"
    if (mapping["size"] != event["model"] or
            mapping["sha256"]["P2.mplan"] != event["plan_sha256"]["P2"] or
            sha256(bounds_file.read_bytes()).hexdigest() != mapping["sha256"]["bounds.txt"]):
        raise ValueError("mapping does not match these P2 commands")
    boundaries = [line.split()[1] for line in bounds_file.read_text().splitlines()]
    labels = boundaries[:-1]
    if boundaries[-1] != "end" or len(labels) != mapping["intervals"]:
        raise ValueError("invalid mapping coverage")
    for run in stock, event:
        if run["warmup"]+run["formal"] != len(run["batches"]):
            raise ValueError("incomplete request series")
        for i, row in enumerate(run["batches"]):
            if row["request"] != i or row["token_set"] != i % 2:
                raise ValueError("incorrect request ordering")
    log = args.events.parent / (args.events.stem + "-logs") / "stages.tsv"
    result_rows = []
    with log.open() as stream:
        for i, row in enumerate(event["batches"]):
            stages = defaultdict(float)
            for expected in labels:
                index, name, duration = next(stream).split()
                ms = float(duration)
                if int(index) != i or name != expected or not math.isfinite(ms) or ms < 0:
                    raise ValueError(f"invalid event interval at request {i}")
                stages[name] += ms
            outside = row["ms"] - sum(stages.values())
            stages["outside_p2_events"] = outside
            result_rows.append(stages)
        if stream.readline():
            raise ValueError("extra stage rows")
    summary = dict(model=event["model"], unit="ms per request", fixture_sha256=event["fixture_sha256"],
                   mapping=mapping, mpc_batches=result_rows,
                   mpc_stages=aggregate(result_rows[event["warmup"]:]))
    for name, run in (("mpc_stock", stock), ("mpc_events", event)):
        formal = run["batches"][run["warmup"]:]
        summary[name] = dict(warmup=run["warmup"], formal=len(formal), wall=quant([r["ms"] for r in formal]),
                             passed=sum(r["passed"] for r in formal), max_abs=max(r["max_abs"] for r in formal))
    if args.plain:
        plain = read(args.plain)
        if any(plain[k] != event[k] for k in ("fixture_sha256", "model", "shape")):
            raise ValueError("FP32 events must use the same model and input tensors")
        for profiled, name in ((True, "plain_events"), (False, "plain_stock")):
            rows = [r for r in plain["batches"] if not r["warmup"] and r["profiled"] == profiled]
            if len(rows) != plain["formal_per_mode"]:
                raise ValueError("incomplete FP32 series")
            summary[name] = dict(warmup=plain["warmup_per_mode"], formal=len(rows), wall=quant([r["ms"] for r in rows]))
            if profiled:
                stages = [dict(r["stages_ms"], outside_fp32_events=r["ms"]-sum(r["stages_ms"].values())) for r in rows]
                summary["plain_stages"] = aggregate(stages)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
