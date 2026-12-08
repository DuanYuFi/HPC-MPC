"""Verify coverage and output distributions for the two reported Medium profiles."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

dense = ("qkv", "att_out", "mlp_up", "mlp_down")
root = Path(__file__).resolve().parent
archive = ZipFile(root / "measurements.zip")

def load(name):
    return json.loads(archive.read(name + ".json"))

def describe(rows, total):
    keys = sorted(rows[0])
    assert all(r.keys() == rows[0].keys() for r in rows)
    p50 = {key: median(r[key] for r in rows) for key in keys}
    return {key: [ms, 100 * ms / total] for key, ms in p50.items()}

def secure(name):
    data = load(name)
    assert data["plan_sha256"] == control["plan_sha256"] and data["fixture_sha256"] == fixture
    assert data["passed_formal"] == 20 and data["shape"] == [2, 8, 50257]
    batches = data["batches"]
    assert len(batches) == 22
    for i, b in enumerate(batches):
        begins, ends = zip(*b["worker_host_windows_ns"])
        assert abs((ends[1] - min(begins)) / 1e6 - b["ms"]) < 1e-8
        assert b["prg_blocks"] == 143955816 and b["prg_base"] == i * b["prg_blocks"]
    formal = batches[2:]
    total = median(b["ms"] for b in formal)
    summary = dict(wall_ms=total, max_abs=max(b["max_abs"] for b in formal),
                   top1=sum(b["top1"] for b in formal))
    if name == "control":
        return summary
    bounds = [line.split() for line in archive.read(name + ".bounds").decode().splitlines()]
    indices = [int(i) for i, _ in bounds]
    assert indices == sorted(set(indices)) and indices[0] == 1 and bounds[-1] == ["91424", "end"]
    labels = [v for _, v in bounds[:-1]]
    if name == "interface":
        # A first-use weight copy can split an interval, but each of these
        # activation calls consumes only intermediate tensors.
        assert labels.count("hal.gelu_a") == 24
    elif name == "model":
        assert labels.count("gelu") == 24
    times = [defaultdict(float) for _ in batches]
    with archive.open(name + "-logs/stages.tsv") as stream:
        for k, line in enumerate(stream):
            request, label, ms = line.decode().split()
            i, j = divmod(k, len(labels))
            assert int(request) == i and label == labels[j] and float(ms) >= 0
            times[i][label] += float(ms)
    assert k + 1 == len(batches) * len(labels)
    for b, r in zip(batches, times):
        r["outside"] = b["ms"] - sum(r.values())
        assert r["outside"] >= 0
        if name == "model":
            r["dense"] = sum(r[k] for k in dense)
    summary.update(intervals=len(labels), stages=describe(times[2:], total))
    return summary

control = load("control")
fixture = control["fixture_sha256"]
out = {name: secure(name) for name in ["control", "model", "interface"]}
plain = load("plain-model")
assert plain["fixture_sha256"] == fixture
modes = {}
for profiled in (False, True):
    rows = [b for b in plain["batches"] if not b["warmup"] and b["profiled"] == profiled]
    assert len(rows) == 20 and sum(b["token_set"] for b in rows) == 10
    modes[profiled] = median(b["ms"] for b in rows)
    if profiled:
        stages = []
        for row in rows:
            r = row["stages_ms"].copy()
            r["outside"] = row["ms"] - sum(r.values())
            r["dense"] = sum(r[k] for k in dense)
            stages.append(r)
        out["plain_model"] = dict(wall_ms=modes[True], stages=describe(stages, modes[True]))
out["plain_control_ms"] = modes[False]
native = load("plain-native")
assert native["fixture_sha256"] == fixture
rows = [r for r in native["batches"] if not r["warmup"]]
assert len(rows) == 20 and all(r["max_abs"] == 0 for r in rows)
stages = [r["activity_ms"].copy() for r in rows]
total = median(sum(r.values()) for r in stages)
for r in stages:
    r["matrix_total"] = sum(r[k] for k in ("aten::mm", "aten::addmm", "aten::bmm"))
out["plain_native"] = dict(activity_ms=total, wall_ms=median(r["wall_ms"] for r in rows),
                           stages=describe(stages, total))
dispatch = load("plain-dispatch")
assert dispatch["fixture_sha256"] == fixture
rows = [row for row in dispatch["batches"] if not row["warmup"]]
assert len(rows) == 20 and all(row["max_abs"] == 0 for row in rows)
stages = []
for row in rows:
    r = row["event_ms"].copy()
    r["outside"] = row["wall_ms"] - sum(r.values())
    assert r["outside"] >= 0
    r["matrix_total"] = sum(r[k] for k in ("aten::linear", "aten::matmul"))
    stages.append(r)
wall = median(row["wall_ms"] for row in rows)
out["plain_dispatch"] = dict(wall_ms=wall, stages=describe(stages, wall))
print(json.dumps(out, indent=2))
