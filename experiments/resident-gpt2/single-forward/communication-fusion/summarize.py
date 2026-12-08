"""Recalculate the wall, per-HAL and ablation tables from measurements.zip."""
import csv
import io
import json
import math
import statistics
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

MODELS = ("small", "medium", "large")


def percentile(values, q):
    ordered = sorted(values)
    index = (len(ordered)-1)*q
    lo = math.floor(index)
    return ordered[lo]+(index-lo)*(ordered[math.ceil(index)]-ordered[lo])


def measurements(archive):
    def read(name):
        return json.loads(archive.read(name))

    timings, operators = {}, {}
    for size in MODELS:
        timings[size] = runs = {}
        base = read(f"{size}/baseline.json")
        plain = read(f"{size}/plain.json")
        assert plain["fixture_sha256"] == base["fixture_sha256"]
        if f"{size}/plain-repeat.json" in archive.namelist():
            repeat = read(f"{size}/plain-repeat.json")
            assert repeat["fixture_sha256"] == plain["fixture_sha256"]
            assert repeat["embedding"] == plain["embedding"] == "gather"
        for name in sorted(archive.namelist()):
            if not name.startswith(size+"/") or not name.endswith(".json"):
                continue
            r = read(name)
            if "passed_formal" not in r:
                continue
            assert r["fixture_sha256"] == base["fixture_sha256"]
            assert (r["warmup"], r["formal"], r["shape"]) == (2,20,[2,8,50257])
            assert r["signals"] == base["signals"] and r["routing"] == base["routing"]
            assert r["mask_exchange"] == base["mask_exchange"] and not r["prg_prefetch"]
            assert len(r["batches"]) == 22 and r["passed_formal"] == 20
            for j,batch in enumerate(r["batches"]):
                assert batch["prg_blocks"] == base["batches"][j]["prg_blocks"]
                assert batch["prg_base"] == j*batch["prg_blocks"]
                assert batch["token_set"] == j%2 and batch["max_abs"] <= 0.02
                windows=batch["worker_host_windows_ns"]
                assert abs(batch["ms"]-(windows[1][1]-min(w[0] for w in windows))/1e6)<1e-7
            formal = r["batches"][2:]
            wall = [b["ms"] for b in formal]
            assert abs(statistics.median(wall)-r["p50_ms"]) < 1e-7
            assert abs(percentile(wall,.95)-r["p95_ms"]) < 1e-7
            runs[Path(name).stem] = dict(p50=r["p50_ms"],p95=r["p95_ms"],
                max_abs=max(b["max_abs"] for b in formal),top1=sum(b["top1"] for b in formal),
                peak_mib=max(r["peak_mib_by_gpu"].values()),startup_ms=r["startup_ms"])
        operators[size] = profiles = {}
        for tag in ("ranking","fused-ranking","final-ranking"):
            path=f"{size}/{tag}.tsv"
            if path not in archive.namelist():
                continue
            totals=defaultdict(lambda:[0.0]*22)
            with archive.open(path) as binary:
                for i,k,v in csv.reader(io.TextIOWrapper(binary),delimiter=" "):
                    totals[k][int(i)] += float(v)
            profiles[tag]={k:statistics.median(v[2:]) for k,v in totals.items()}
    return timings,operators


def main():
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("measurements.zip")
    with zipfile.ZipFile(path) as archive:
        timings,operators=measurements(archive)
    print(json.dumps({"wall_ms":timings,"p2_hal_ms":operators},indent=2))


if __name__ == "__main__":
    main()
