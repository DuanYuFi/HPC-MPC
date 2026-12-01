"""Place markers in a diagnostic HAL copy using the concrete single-forward PPHLO."""
import argparse
from bisect import bisect_right
from pathlib import Path
import re


def stage_labels(source, layers):
    ops, lines, source_op = [], [], {}
    for line_no, line in enumerate(source.splitlines(), 1):
        match = re.match(r"^    %(\d+) = pphlo\.(\w+)", line)
        if match:
            if int(match[1]) != len(ops):
                raise ValueError(f"non-consecutive top-level SSA result on line {line_no}")
            ops.append(match[2])
            lines.append(line)
        if ops:
            # Reducer-body HAL operations belong to their enclosing top-level reduction.
            source_op[line_no] = len(ops) - 1

    def expect(i, *names):
        if ops[i:i + len(names)] != list(names):
            raise ValueError(f"expected {names} at %{i}, read {ops[i:i + len(names)]}")

    def unique(start, stop, op):
        result, = [i for i in range(start, stop) if ops[i] == op]
        return result

    dots = [i for i, op in enumerate(ops) if op == "dot"]
    if len(dots) != 4 * layers + 1:
        raise ValueError(f"expected {layers} four-projection blocks and one LM head, got {len(dots)} dots")
    emb, = [i for i, line in enumerate(lines) if "@gpu_mpc.embedding(" in line]
    expect(emb, "custom_call", "slice", "broadcast", "add", "iota")
    mask_end, = [i for i in range(emb, dots[0]) if "@spu.prefer_a(" in lines[i]]
    bounds = {0: "setup", emb: "embedding", emb + 4: "setup", mask_end + 1: "norm"}
    for n in range(layers):
        qkv, att, up, down = dots[4*n:4*n+4]
        score, context = [i for i in range(qkv, att) if ops[i] == "dot_general"]
        softmax = unique(score + 1, unique(score, context, "exponential"), "slice")
        div = unique(softmax, context, "divide")
        for dot in (qkv, att, up, down):
            expect(dot - 2, "reshape", "transpose", "dot", "broadcast", "add", "reshape")
        for dot in (att, down):
            expect(dot + 4, "add")
        if "@gpu_mpc.gelu_tanh(" not in lines[up + 4]:
            raise ValueError(f"missing GeLU after MLP up-projection %{up}")
        bounds.update({qkv-2: "qkv", qkv+3: "qk", softmax: "softmax", div+1: "pv",
                       att-1: "att_out", att+4: "residual", att+5: "norm",
                       up-2: "mlp_up", up+4: "gelu", down-2: "mlp_down",
                       down+4: "residual", down+5: "norm"})
    head = dots[-1]
    expect(head-2, "reshape", "transpose", "dot", "reshape")
    if "2x8x50257x" not in lines[head+1] or head+2 != len(ops):
        raise ValueError("expected one terminal [2,8,50257] logits result")
    bounds[head-2] = "lm"
    keys = sorted(bounds)
    return {n: bounds[keys[bisect_right(keys, i)-1]] for n, i in source_op.items()}


def mark(pphlo, hal, dest, layers):
    by_line = stage_labels(pphlo.read_text(), layers)
    source = hal.read_text()
    locs = {int(i): int(n) for i, n in re.findall(r'#loc(\d+) = loc\("[^"]+":(\d+):\d+\)', source)}
    output, labels = [], []
    for line in source.splitlines():
        if re.match(r"^    %\d+ =", line):
            stage = by_line[locs[int(re.search(r"loc\(#loc(\d+)\)", line)[1])]]
        elif line.startswith("    return "):
            stage = "reveal"
        else:
            output.append(line)
            continue
        if not labels or labels[-1] != stage:
            k = len(labels)
            output.append(f'    %marker{k} = "hal.constant"() <{{value = dense<{9000000000+k}> : tensor<i64>}}> : () -> tensor<i64>')
            labels.append(stage)
        output.append(line)
    if labels[-1] != "reveal" or labels.count("qkv") != layers:
        raise ValueError("HAL source locations do not cover the requested model")
    (dest / "tag.hal.mlir").write_text("\n".join(output) + "\n")
    (dest / "labels.txt").write_text("\n".join(labels) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["pphlo", "hal", "dest"]:
        p.add_argument(arg, type=Path)
    p.add_argument("layers", type=int)
    a = p.parse_args()
    mark(a.pphlo, a.hal, a.dest, a.layers)
