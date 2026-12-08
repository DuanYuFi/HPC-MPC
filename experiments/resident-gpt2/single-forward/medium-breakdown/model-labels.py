"""Map source stages onto fused commands and cross-check every HAL transition."""
import argparse
from bisect import bisect_right
from pathlib import Path
import re

parser = argparse.ArgumentParser(description=__doc__)
for name in ["tagged_hal", "labels", "hal_trace", "p2_nodes", "fusion_map", "hal_bounds", "output"]:
    parser.add_argument(name, type=Path)
parser.add_argument("commands", type=int)
parser.add_argument("--interface-output", type=Path, help="attribute expanded work to the caller-visible HAL op")
a = parser.parse_args()
labels = a.labels.read_text().splitlines()
ops = []
for line in a.tagged_hal.read_text().splitlines():
    marker = re.match(r"    %marker(\d+) =", line)
    op = re.match(r'    %\d+ = "(hal\.[^"]+)"', line)
    if marker:
        stage = labels[int(marker[1])]
    elif op:
        ops.append((op[1], stage))
    elif line.startswith("    return "):
        ops.append(("func.return", stage))

trace = [(int(fields[1]), fields[2]) for line in a.hal_trace.read_text().splitlines()
         if (fields := line.split()) and fields[0] == "hal_node"]
nodes = list(map(int, a.p2_nodes.read_text().split()))
gelus = sum(op == "hal.gelu_a" for op, _ in ops)
extra, remainder = divmod(len(trace) - len(ops), gelus)
assert gelus == 24 and not remainder
expanded = []
body = None
for op, stage in ops:
    if op == "hal.gelu_a":
        start = len(expanded)
        actual = [name for _, name in trace[start:start + 1 + extra]]
        assert stage == "gelu" and actual[0] == "hal.msb_a2b" and (body is None or body == actual)
        body = actual
        expanded.extend((kernel, stage, op) for kernel in body)
    else:
        expanded.append((op, stage, op))
assert [op for op, _, _ in expanded] == [name for _, name in trace]

maps = [list(map(int, line.split()[1:])) for line in a.fusion_map.read_text().splitlines()
        if line.startswith("fusion_map ")]
n, remainder = divmod(len(maps), 3)
assert not remainder
ranges = maps[n:2*n]
ends = [end for _, end, _, _ in ranges]
assert ends == sorted(ends)
def remap(i):
    j = bisect_right(ends, i) - 1
    if j + 1 < len(ranges):
        assert i <= ranges[j+1][0]  # No event can cut a fused HAL instruction.
    return i if j < 0 else i - ends[j] + ranges[j][3]

starts = [remap(nodes[node]) for node, _ in trace]
assert starts == sorted(starts) and expanded[-1] == ("func.return", "reveal", "func.return")
model = [(1, "prg"), (3, "resident_copies")]
hal = [(1, "prg"), (3, "inputs")]
interface = model.copy()
for start, end, (op, stage, caller) in zip(starts, starts[1:] + [a.commands], expanded):
    if start == end:
        continue
    caller = "reveal" if caller == "func.return" else caller
    if interface[-1][1] != caller:
        interface.append((start, caller))
    if model[-1][1] != stage:
        model.append((start, stage))
    if hal[-1][1] != op:
        hal.append((start, op))
recorded = [(int(k), v) for line in a.hal_bounds.read_text().splitlines() for k, v in [line.split()]]
assert hal[:-1] == recorded[:-1] and hal[-1] == (recorded[-1][0], "func.return")
model.append((a.commands, "end"))
a.output.write_text("".join(f"{k} {v}\n" for k, v in model))
if a.interface_output:
    interface.append((a.commands, "end"))
    assert sum(label == "hal.gelu_a" for _, label in interface) == 24
    a.interface_output.write_text("".join(f"{k} {v}\n" for k, v in interface))
