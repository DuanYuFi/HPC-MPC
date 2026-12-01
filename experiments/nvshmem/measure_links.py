"""Run in the experiment directory containing ipc/, nv/, and the pingpong executable."""
import json
from pathlib import Path
import statistics
import struct
import subprocess
import sys

root = Path.cwd()
sys.path.insert(0, str(root / 'ipc/src'))
from plan_set import publish_set

def run(*args):
    subprocess.run(args, check=True)

def main():
    results = []
    for size in (128, 12288, 393216, 33554432):
        base = root / f'links-{size}'
        raw = base / 'raw'
        raw.mkdir(parents=True, exist_ok=True)
        run(root / 'pingpong', str(size), raw)
        plan = base / 'plan'
        publish_set(raw, base / 'staging', plan)
        for link, indices in [('NV2', ['0', '1', '2']), ('NV1', ['2', '0', '1'])]:
            config = base / link
            run(sys.executable, root / 'ipc/deploy/parties/configure.py', '--directory',
                config, '--gpus', *indices)
            for mode in ('ipc', 'nv'):
                out = config / mode
                out.mkdir(exist_ok=True)
                jobs = out / 'jobs.json'
                jobs.write_text(json.dumps([dict(p1_inputs='.', p2_inputs='.', output=f'{i}.bin')
                                            for i in range(12)]))
                timing = out / 'timing.json'
                run(sys.executable, root / mode / 'deploy/parties/local-run', plan,
                    '--config', config / 'parties.toml', '--batch-manifest', jobs,
                    '--timings', timing, '--trace-dir', out, '--timeout', '90')
                rows = json.loads(timing.read_text())['batches']
                assert len(rows) == 12
                samples = []
                for i, batch in enumerate(rows):
                    assert struct.unpack('<Q', (out / f'{i}.bin').read_bytes()) == (i+1,)
                    start, end = batch['worker_host_windows_ns'][1]
                    samples.append((end-start)/1000/32)
                results.append(dict(link=link, gpus=indices, backend=mode, bytes=size,
                                    rtt_us=samples, formal_median_us=statistics.median(samples[2:])))
                (root / 'links.json').write_text(json.dumps(results, indent=2))
if __name__ == '__main__':
    main()
