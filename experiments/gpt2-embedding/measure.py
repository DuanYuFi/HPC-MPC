"""Generate GPT-2 fixtures or replay the historical FP32 and external-owner experiments."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def batches():
    return [np.arange(16, dtype=np.int32).reshape(2, 8),
            np.array([[50256, 1, 9, 9, 15, 7, 0, 42],
                      [0, 5, 2, 6, 6, 31, 49, 50256]], dtype=np.int32)]


def plain(args):
    import torch
    from runpy import run_path
    sys.path.insert(0, str(ROOT / 'src'))
    entry = run_path(str(ROOT / 'src' / f'gpt2-{args.size}.py'))
    factory = entry['model_factory']
    torch.manual_seed(63)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = factory().eval()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
                torch.nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.zeros_(module.bias)
    host = model.state_dict()
    dest = args.data / 'weights'
    dest.mkdir(parents=True, exist_ok=True)
    for name, value in host.items():
        value.numpy().tofile(dest / (name + '.bin'))
    ids = [torch.from_numpy(x) for x in batches()]
    for i, batch in enumerate(ids):
        path = args.data / f'tokens{i}'
        path.mkdir(exist_ok=True)
        batch.numpy().tofile(path/'input0.bin')
    model.cuda()
    params = model.state_dict()
    x = torch.empty_like(ids[0], device='cuda')
    fixture_only = args.mode == 'fixture'
    times = []
    with torch.inference_mode():
        for batch in ids:
            tokens = batch.cuda()
            hot = (tokens[..., None] == torch.arange(50257, device='cuda')).float()
            assert torch.equal(model.wte(tokens), hot @ model.wte.weight)
        torch.cuda.synchronize()
        for k in range(len(ids) if fixture_only else args.batches):
            j = k % len(ids)
            if not fixture_only:
                start = time.monotonic_ns()
                for name, value in host.items():
                    params[name].copy_(value, non_blocking=True)
            x.copy_(ids[j], non_blocking=True)
            pos = torch.arange(x.shape[1], device=x.device)
            future = pos[:, None] < pos[None, :]
            h = model.wte(x) + model.wpe.weight[:x.shape[1]]
            for block in model.h:
                h = block(h, future)
            logits = torch.nn.functional.linear(model.ln_f(h), model.wte.weight).cpu()
            if not fixture_only:
                times.append((time.monotonic_ns()-start)/1e6)
            if k < len(ids):
                np.save(args.data/f'ref{j}.npy', logits.numpy())
    if not fixture_only:
        save(args.data/'plain.json', dict(times_ms=times,torch=str(torch.__version__),
                                          gpu=torch.cuda.get_device_name(),warmup=2))


def mpc(args):
    refs = [np.load(args.data / f'ref{j}.npy') for j in range(2)]
    root = args.results
    root.mkdir(parents=True, exist_ok=True)
    manifest = [dict(p1_inputs=str(args.data / 'weights'), p2_inputs=str(args.data / f'tokens{i%2}'),
                     output=f'logits{i}.bin') for i in range(args.batches)]
    save(root/'batches.json', manifest)
    with (root/'memory.csv').open('w') as log:
        sampler = subprocess.Popen(['nvidia-smi','--query-gpu=index,memory.used',
                                    '--format=csv,noheader,nounits','-lms','200'],stdout=log)
        try:
            subprocess.run([args.launcher_python,ROOT/'src/me',args.plan,'--external-inputs',
                            '--batch-manifest',root/'batches.json','--timings',root/'mpc.json',
                            '--trace-dir',root/'traces','--timeout','3600'],check=True)
        finally:
            sampler.terminate()
            sampler.wait()
    rows = json.loads((root/'mpc.json').read_text())['batches']
    errors = []
    for i in range(len(rows)):
        ref = refs[i%len(refs)]
        result = np.fromfile(root/f'logits{i}.bin',np.float32).reshape(ref.shape)
        diff = abs(ref-result)
        errors.append(dict(max_abs=float(diff.max()),mae=float(diff.mean()),
                           top1=int((result.argmax(-1)==ref.argmax(-1)).sum())))
    save(root/'validation.json',errors)
    print('P50/P95 ms',np.percentile([r['e2e_ms'] for r in rows[2:]],[50,95]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['fixture','plain','mpc'])
    cli.add_argument('--data',type=Path,required=True)
    cli.add_argument('--launcher-python', default=sys.executable, help='Python for the stdlib-only me launcher')
    cli.add_argument('--plan',type=Path)
    cli.add_argument('--results',type=Path)
    cli.add_argument('--size', choices=('small', 'medium', 'large'), default='medium')
    cli.add_argument('--batches',type=int,default=22)
    args = cli.parse_args()
    args.data=args.data.resolve()
    if args.mode=='mpc' and not (args.plan and args.results):
        cli.error('mpc requires --plan and --results')
    (mpc if args.mode=='mpc' else plain)(args)
