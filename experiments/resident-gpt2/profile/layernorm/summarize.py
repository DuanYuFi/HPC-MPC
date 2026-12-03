"""Recompute the LayerNorm summary from the Aliyun measurements."""
import json
import statistics
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FORMAL = range(2, 12)
PHASES = ("stats", "rsqrt", "affine")
FINE = ("other_stats", "public_width_div", "reduction", "range", "poly", "restore", "affine")


def p50(hist):
    return statistics.median(hist[i] for i in FORMAL)


def p95(hist):
    values = sorted(hist[i] for i in FORMAL)
    return values[-2] + 0.55 * (values[-1] - values[-2])


def summarize(archive):
    def lines(name):
        return archive.extractfile("./" + name).read().decode().splitlines()

    def load(name):
        return json.loads("\n".join(lines(name)))

    def samples(name, stages=("stages.tsv",)):
        return [[(int(i), k, float(v)) for i, k, v in
                 (line.split() for line in lines(f"{name}/{file}"))] for file in stages]

    result = {"decode": {}, "forward": {}, "wait_probe": {}, "plan_counts_P2": {}}
    token_ids = None
    all_modes = {}
    for mode in ("coarse", "split", "clocks", "classes"):
        rows = load(f"{mode}/requests.json")
        tokens = rows[0]["ids"]
        assert len(rows) == 12 and len(tokens[0]) == 17
        assert all(r["ids"] == tokens and r["prg_base"] == i*r["prg_blocks"] for i,r in enumerate(rows))
        if token_ids is not None:
            assert token_ids == tokens
        token_ids = tokens
        records, = samples(mode)
        labels = [line.split()[1] for line in lines(f"{mode}/bounds.txt")][:-1]
        totals = [Counter() for _ in rows]
        for index, (i, k, v) in enumerate(records):
            assert i == index // len(labels) and k == labels[index % len(labels)] and v >= 0
            if k.startswith("sample_"):
                _, norm, phase, group = k.split("_")
                totals[i][f"sample_{group}"] += v
                totals[i][f"sample_{phase}_{group}"] += v
                totals[i][f"norm_{norm}"] += v
                k = phase
            if k in ("norm", *PHASES, *FINE):
                totals[i][k] += v
                totals[i]["total"] += v
        assert len(records) == len(labels) * len(rows)
        all_modes[mode] = totals
        wall = [r["ms"] for r in rows]
        ln = [t["total"] for t in totals]
        result["decode"][mode] = {
            "request_p50_ms": p50(wall), "request_p95_ms": p95(wall),
            "ln_p50_ms": p50(ln), "ln_p95_ms": p95(ln),
            "max_abs_formal": max(rows[i]["max_abs"] for i in FORMAL),
            "phase_p50_ms": {k: p50([t[k] for t in totals]) for k in (*FINE, *PHASES)
                             if k in totals[0]},
        }
    fine = all_modes["split"]
    result["decode"]["split"]["rsqrt_p50_ms"] = p50([
        sum(t[k] for k in ("range", "poly", "restore")) for t in fine
    ])
    # Compare exactly the same three LayerNorm positions per step in both runs.
    selected = {25 * step + pos for step in range(10) for pos in (0, 13, 24)}
    by_request = defaultdict(list)
    for i, k, v in samples("coarse")[0]:
        if k == "norm":
            by_request[i].append(v)
    assert all(len(a) == 250 for a in by_request.values())
    c = all_modes["classes"]
    parts = {k: p50([t[k] for t in c]) for k in c[0] if k.startswith("sample_")}
    parts["sample_total_ms"] = p50([sum(t[f"norm_{n}"] for n in selected) for t in c])
    parts["same_calls_coarse_ms"] = p50([sum(row[n] for n in selected) for row in (by_request[i] for i in range(12))])
    result["sampled_30_calls_ms"] = parts
    for rank in ("P1", "P2", "P3"):
        totals = [Counter() for _ in range(12)]
        for line in lines(f"clocks/{rank}-waits.tsv"):
            i, phase, count, ns, stalled, _, _, _ = line.split()
            t = totals[int(i)]
            t[phase] = int(ns) / 1e6
            t["load_and_poll_ms"] += int(ns) / 1e6
            t["wait_calls"] += int(count)
            t["waits_with_retry"] += int(stalled)
        result["wait_probe"][rank] = {k: p50([t[k] for t in totals]) for k in totals[0]}
    for size, calls in (("small", 25), ("medium", 49)):
        case = "forward-" + size
        records, = samples(case, ("P2.tsv",))
        sums = [Counter() for _ in range(12)]
        for i,k,v in records:
            if k in ("norm", "norm_rsqrt"):
                sums[i][k] += v
                sums[i]["count"] += k == "norm_rsqrt"
        assert all(t["count"] == calls for t in sums)
        val = load(case + "/validation.json")
        result["forward"][size] = {
            "ln_p50_ms": p50([t["norm"] + t["norm_rsqrt"] for t in sums]),
            "rsqrt_p50_ms": p50([t["norm_rsqrt"] for t in sums]),
            "max_abs_formal": max(val[i]["max_abs"] for i in FORMAL),
            "min_top1_formal": min(val[i]["top1"] for i in FORMAL),
        }
    for line in lines("counts.tsv"):
        phase, metric, number = line.split()
        result["plan_counts_P2"].setdefault(phase, {})[metric] = int(number)
    result["globaltimer_unit"] = "ns; wait sums converted to ms, independently on each GPU"
    result["graph_calibration"] = [
        dict(words=int(w), nodes=int(n), graph_p50_ms=float(m), graph_p95_ms=float(p))
        for w,n,m,p in (line.split() for line in lines("floor.tsv"))
    ]
    return result


if __name__ == "__main__":
    with tarfile.open(ROOT / "measurements.tar.gz", "r:gz") as archive:
        print(json.dumps(summarize(archive), indent=2, allow_nan=False))
