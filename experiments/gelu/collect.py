"""Collect the paired GPT-2 runs, including warmups and sampled per-device peaks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

MODES = ('tanh', 'bolt', 'bolt-shared', 'puma', 'puma-shared')


def collect(directory, sizes):
    report = {}
    for size in sizes:
        root = directory / size
        models = report[size] = {}
        refs = [np.load(root / 'data' / f'ref{i}.npy') for i in range(2)]
        for mode in MODES:
            path = root / mode
            timings = json.loads((path/'mpc.json').read_text())['batches']
            peaks = [0, 0, 0]
            with (path/'memory.csv').open() as file:
                for gpu, used in csv.reader(file):
                    i = int(gpu)
                    peaks[i] = max(peaks[i], int(used))
            rows = []
            for i, t in enumerate(timings):
                ref = refs[i % 2]
                logits = np.fromfile(path/f'logits{i}.bin', np.float32).reshape(ref.shape)
                baseline = np.fromfile(root/'tanh'/f'logits{i}.bin', np.float32).reshape(ref.shape)
                assert np.isfinite(logits).all()
                if i:
                    prev = timings[i-1]
                    assert t['prg_base'] == prev['prg_base'] + prev['prg_blocks']
                error = abs(logits-ref)
                rows.append(dict(batch=i, warmup=i < 2, tokens=i % 2, e2e_ms=t['e2e_ms'],
                                 protocol_ms=t['protocol_ms'], prg_blocks=t['prg_blocks'],
                                 external_share_ms=t['external_share_ms'], max_abs=float(error.max()),
                                 mae=float(error.mean()), top1_matches=int((logits.argmax(-1)==ref.argmax(-1)).sum()),
                                 max_abs_vs_tanh=float(abs(logits-baseline).max())))
            assert len(rows) == 10 and min(peaks) > 0
            measured = rows[2:]
            p50, p95 = np.percentile([r['e2e_ms'] for r in measured], [50,95])
            models[mode] = dict(p50_ms=p50, p95_ms=p95, peak_mib=peaks,
                                mean_mae=float(np.mean([r['mae'] for r in measured])),
                                max_abs=max(r['max_abs'] for r in measured),
                                passed=sum(r['max_abs'] <= 0.02 for r in measured),
                                top1_matches=sum(r['top1_matches'] for r in measured), batches=rows)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--sizes', nargs='+', choices=('small', 'medium', 'large'),
                        default=('small', 'medium'))
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect(args.directory, args.sizes), indent=2, allow_nan=False)+'\n')
