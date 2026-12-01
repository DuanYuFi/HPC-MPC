"""Job staging and timing aggregation shared by three-party launchers."""
import json
import os
from pathlib import Path
import tempfile


def read_batches(parser, args):
    single = (args.p1_inputs, args.p2_inputs, args.output)
    if args.batch_manifest is None:
        if not all(single):
            parser.error("provide --p1-inputs, --p2-inputs and --output or --batch-manifest")
        return [single]
    if any(single):
        parser.error("--batch-manifest supplies all input and output paths")
    rows = json.loads(args.batch_manifest.read_text())
    if not isinstance(rows, list) or not rows:
        parser.error("expected a nonempty JSON array in --batch-manifest")
    batches = []
    for row in rows:
        keys = ("p1_inputs", "p2_inputs", "output")
        if not isinstance(row, dict) or any(
            not isinstance(row.get(k), str) or not row[k] or "\0" in row[k] for k in keys
        ):
            parser.error("each batch needs p1_inputs, p2_inputs and output paths")
        batches.append(tuple(args.batch_manifest.parent / row[k] for k in keys))
    return batches


def gpu_jobs(resources, directory, batches, graph, external=False):
    # Only P2 receives result paths, and each worker sees only its own input directory.
    schedules = [bytearray() for _ in range(3)]
    staging_dirs = {}
    pending = []
    for i, (p1, p2, output) in enumerate(batches):
        parent = output.absolute().parent
        if parent not in staging_dirs:
            staging_dirs[parent] = Path(resources.enter_context(tempfile.TemporaryDirectory(dir=parent)))
        staged = staging_dirs[parent] / str(i)
        # The parent publishes graph outputs after all workers finish. Eager
        # workers already coordinate publication of every nonfinal batch.
        publish = output if not graph and i + 1 < len(batches) else ""
        if not publish:
            pending.append((staged, output))
        worker_dirs = ("", "") if external else (p1, p2)
        for schedule, fields in zip(schedules, [(worker_dirs[0], "", ""), (worker_dirs[1], staged, publish), ("", "", "")]):
            for field in fields:
                schedule.extend(os.fsencode(field) + b"\0")
    paths = [directory / f"jobs-{rank}" for rank in range(3)]
    for path, schedule in zip(paths, schedules):
        path.write_bytes(schedule)
    return paths, pending


def collect_timings(files, launched, exited, owners):
    mask_exchange = []
    routing = []
    signals = []
    host_windows = []
    arenas = []
    workers = []
    external = []
    for rank, path in enumerate(files):
        batches = []
        windows = []
        for line in path.read_text().splitlines():
            kind, *fields = line.split()
            if kind == "signals":
                src, dst, storage = fields
                signals.append(dict(src=int(src), dst=int(dst), storage=storage))
                continue
            values = list(map(int, fields))
            if kind == "mask_exchange":
                src, peer, total, first, generated = values
                mask_exchange.append(dict(src=src, peer=peer, total_blocks=total,
                                          first_block=first, generated_blocks=generated))
                continue
            if kind == "routing":
                src, dst, cutoff, fused, copied = values
                routing.append(dict(src=src, dst=dst, cutoff_bytes=cutoff,
                                    put_signal=fused, p2p_memcpy=copied))
                continue
            if kind == "session":
                continue
            if kind == "owner":
                if values[0]: owners.add(rank)
                continue
            if kind == "external":
                external.append(values)
                continue
            if kind == "host":
                windows.append(values)
                continue
            if kind == "arena":
                src, dst, size = values
                arenas.append(dict(src=src, dst=dst, bytes=size))
            else:
                batch, start, ready, done, end, base, blocks = values
                if batch != len(batches):
                    raise ValueError("unexpected batch in worker metrics")
                batches.append((start, ready, done, end, base, blocks))
        workers.append(batches)
        host_windows.append(windows)
    if len({len(rows) for rows in workers}) != 1:
        raise ValueError("incomplete worker metrics")
    results = []
    for rows in zip(*workers):
        start, ready, done, end, base, blocks = zip(*rows)
        if len(set(base)) != 1 or len(set(blocks)) != 1:
            raise ValueError("inconsistent random intervals")
        results.append(dict(start_ns=min(start), end_ns=max(end),
                            protocol_ms=(max(done) - min(ready)) / 1e6,
                            io_inclusive_ms=(max(end) - min(start)) / 1e6,
                            prg_base=base[0], prg_blocks=blocks[0]))
    if any(host_windows):
        if any(len(w) != len(results) for w in host_windows):
            raise ValueError("incomplete host timing records")
        for i, result in enumerate(results):
            start = min(host_windows[p][i][0] for p in owners) if owners else host_windows[1][i][0]
            end = host_windows[1][i][1]
            result["worker_host_windows_ns"] = [w[i] for w in host_windows]
            result.update(host_start_ns=start, logits_ready_ns=end, e2e_ms=(end - start) / 1e6)
    if external:
        if len(external) != len(results) or any(len(w) != 4 for w in external):
            raise ValueError("incomplete external input timing records")
        for timing, (s0, e0, s1, e1) in zip(results, external):
            timing["external_owner_windows_ns"] = [[s0, e0], [s1, e1]]
            start = min(s0, s1)
            timing["external_share_ms"] = (max(e0, e1) - start) / 1e6
            timing["host_start_ns"] = start
            timing["e2e_ms"] = (timing["logits_ready_ns"] - start) / 1e6
    return dict(signals=signals, routing=routing, mask_exchange=mask_exchange, startup_ms=(min(w[0][0] for w in workers) - launched) / 1e6,
                session_ms=(exited - launched) / 1e6, arenas=arenas, batches=results)


def protocol_counters(timing):
    """Extract link configuration and per-batch PRG intervals for correctness checks."""
    result = {key: timing[key] for key in ("signals", "routing", "mask_exchange", "arenas")}
    result["batches"] = [
        {"prg_base": row["prg_base"], "prg_blocks": row["prg_blocks"]}
        for row in timing["batches"]
    ]
    return result
