"""Compile or measure resident single-forward GPT-2 ablations on the original fixture."""
import argparse
from collections import Counter
from dataclasses import dataclass, asdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'experiments/gelu'))
from benchmark_profile import KERNELS, write_profile
sys.path.insert(0, str(ROOT/'src'))
from plan_set import publish_set
from pphlo_to_hal.compiler import compiler_path


@dataclass(frozen=True)
class Variant:
    gelu: str = 'bolt'
    embedding: str = 'arithmetic'
    truncation: str = 'TruncPrSp'
    route: str = 'hybrid'
    masks: str = 'split'


CASES = {
    'baseline': Variant(),
    **{'gelu-' + name: Variant(gelu=name) for name in ('tanh', 'bolt-shared', 'puma', 'puma-shared')},
    'embedding-compare': Variant(embedding='comparison'),
    'truncprsp': Variant(gelu='tanh', embedding='comparison'),
    'trunc1': Variant(gelu='tanh', embedding='comparison', truncation='Trunc1'),
    **{'local-' + route: Variant(route=route, masks='local') for route in ('copy', 'hybrid', 'fused')},
}
LAYERS = {'small': 12, 'medium': 24, 'large': 36}
EDGES = {(a, b) for a in range(3) for b in range(3) if a != b}
TRUNC_TARGET = '//experiments/resident-gpt2/single-forward/variants:trunc1-compiler'


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def plan_hashes(folder):
    return {f'P{i}': sha(folder / 'plans' / f'P{i}.mplan') for i in range(1, 4)}


def check_hal(folder, variant, size):
    hal = (folder / 'model.hal.mlir').read_text()
    counts = Counter(re.findall(r'"(hal\.\w+)"\s*\(', hal))
    kernels = {k: counts['hal.' + k] for k in KERNELS.values()}
    expected = {k: LAYERS[size] if variant.gelu != 'tanh' and k == KERNELS[variant.gelu] else 0 for k in kernels}
    if kernels != expected or not counts['hal.trunc_a'] or counts['hal.one_hot_a'] != int(variant.embedding == 'arithmetic'):
        raise ValueError(f'wrong HAL for {variant}: GeLU={kernels}, one_hot={counts["hal.one_hot_a"]}, trunc={counts["hal.trunc_a"]}')
    return {'hal_sha256': sha(folder / 'model.hal.mlir'), 'hal_op_counts': counts}


def is_base_plan(variant):
    return (variant.gelu, variant.embedding, variant.truncation) == ('bolt', 'arithmetic', 'TruncPrSp')


def compile_cases(args):
    check_hal(args.base, CASES['baseline'], args.size)
    base_hashes = plan_hashes(args.base)
    if all(is_base_plan(CASES[name]) for name in args.cases):
        return
    args.directory.mkdir(parents=True, exist_ok=True)
    pphlo = args.pphlo or args.directory/'model.pphlo.mlir'
    if not args.pphlo and not pphlo.exists():
        env = dict(os.environ)
        env.pop('VIRTUAL_ENV', None)
        subprocess.run([ROOT/'src/mc', env.get('MODEL_SOURCE', ROOT/'src'/f'gpt2-{args.size}.py'),
                        '--emit', 'pphlo', '-o', pphlo], cwd=ROOT, env=env, check=True)
    if not pphlo.is_file():
        raise FileNotFoundError(pphlo)
    pphlo_hash = sha(pphlo)
    lowering_tool = shutil.which(compiler_path())
    if lowering_tool is None:
        raise FileNotFoundError(compiler_path())
    lowering_hash = sha(Path(lowering_tool))
    default_compiler = os.environ.get('RESIDENT_COMPILER')
    if not default_compiler:
        subprocess.run(['bazel', 'build', '//experiments/resident-gpt2:compiler'], cwd=ROOT, check=True)
        default_compiler = ROOT/'bazel-bin/experiments/resident-gpt2/compiler'
    base_manifest = json.loads((args.base/'binds.json').read_text())
    if sha(args.base/'model.hal.mlir') != base_manifest['hal_sha256']:
        raise ValueError('wrong HAL for baseline bindings')
    for name in args.cases:
        variant = CASES[name]
        if is_base_plan(variant):
            continue
        dest = args.directory / name
        with tempfile.TemporaryDirectory(dir=args.directory) as temp:
            out = Path(temp) / 'plan'
            out.mkdir()
            profile = out / 'profile.json'
            write_profile(variant.gelu, profile)
            if variant.embedding == 'comparison':
                contents = json.loads(profile.read_text())
                contents['kernels'] = [k for k in contents['kernels'] if k['kernel'] != 'one_hot_a']
                profile.write_text(json.dumps(contents) + '\n')
            compiler = Path(default_compiler)
            if variant.truncation == 'Trunc1':
                supplied = os.environ.get('RESIDENT_TRUNC1_COMPILER')
                if not supplied:
                    subprocess.run(['bazel', 'build', TRUNC_TARGET], cwd=ROOT, check=True)
                compiler = Path(supplied or ROOT/'bazel-bin'/TRUNC_TARGET[2:].replace(':', '/'))
            provenance = dict(variant=asdict(variant), compiler_sha256=sha(compiler),
                              pphlo_sha256=pphlo_hash, profile_sha256=sha(profile),
                              lowering_tool_sha256=lowering_hash)
            if dest.exists():
                prior = json.loads((dest/'variant.json').read_text())
                if (all(prior.get(k) == value for k, value in provenance.items()) and
                        check_hal(dest, variant, args.size)['hal_sha256'] == prior['hal_sha256'] and
                        plan_hashes(dest) == prior['plan_sha256']):
                    continue
                raise ValueError(f'existing plans have different inputs or hashes: {dest}; select a fresh plan directory')
            hal = out/'model.hal.mlir'
            # Native mergeInputs rejects mismatched shapes, dtypes, names and owners.
            subprocess.run([lowering_tool, pphlo, '--protocol', profile, '--input-bindings',
                            args.base/'binds.json', '-o', hal], cwd=ROOT, check=True)
            manifest = dict(base_manifest, hal_sha256=sha(hal))
            (out/'binds.json').write_text(json.dumps(manifest, indent=2)+'\n')
            raw = Path(temp)/'raw'
            raw.mkdir()
            subprocess.run([compiler, hal, raw, profile], cwd=ROOT, check=True)
            publish_set(raw, Path(temp)/'staged', out/'plans')
            record = check_hal(out, variant, args.size)
            hashes = plan_hashes(out)
            if hashes == base_hashes:
                raise ValueError(f'{name}: unchanged executable plans')
            record.update(provenance, plan_sha256=hashes)
            (out / 'variant.json').write_text(json.dumps(record, indent=2) + '\n')
            out.rename(dest)
    # Both truncation plans start from an identical HAL, but use different backends.
    pair = [args.directory / name for name in ('truncprsp', 'trunc1')]
    if all(p.exists() for p in pair):
        a, b = [json.loads((p/'variant.json').read_text()) for p in pair]
        if a['hal_sha256'] != b['hal_sha256'] or a['plan_sha256'] == b['plan_sha256']:
            raise ValueError('Trunc1 and TruncPrSp must have identical HAL and distinct executable plans')


def check_routes(result, variant):
    rows = result['routing']
    if len(rows) != 6 or {(r['src'], r['dst']) for r in rows} != EDGES:
        raise ValueError('missing directed route records')
    for row in rows:
        cutoff, fused, copied = (row[k] for k in ('cutoff_bytes', 'put_signal', 'p2p_memcpy'))
        valid = {'copy': cutoff == 0 and fused == 0 and copied > 0,
                 'hybrid': cutoff in (192*1024, 448*1024) and min(fused, copied) > 0,
                 'fused': cutoff == (1 << 64)-1 and fused > 0 and copied == 0}
        if not valid[variant.route]:
            raise ValueError(f'{variant.route} route differs from measured {row}')
    if variant.masks == 'split':
        exchanges = {(r['src'], r['peer']): r for r in result['mask_exchange']}
        if set(exchanges) != EDGES or len(result['mask_exchange']) != 6:
            raise ValueError('missing pairwise mask exchanges')
        for a, b in sorted(EDGES):
            if a >= b:
                continue
            low, high = exchanges[a,b], exchanges[b,a]
            n = low['total_blocks']
            if (n <= 0 or high['total_blocks'] != n or low['first_block'] != 0 or
                    low['generated_blocks'] != n//2 or high['first_block'] != n//2 or high['generated_blocks'] != n-n//2):
                raise ValueError(f'wrong mask split: {low}, {high}')
    elif result['mask_exchange'] or result['aes'] != 'bitsliced-local' or len(result['local_bitsliced']) != 6:
        raise ValueError('expected local bitsliced AES on all six directed schedules')


def measure_cases(args):
    args.output.mkdir(parents=True, exist_ok=True)
    for session in range(args.first_session, args.first_session + args.sessions):
        # Reverse the order for the second independent session to cover order effects.
        for name in (args.cases if session % 2 else reversed(args.cases)):
            variant = CASES[name]
            folder = args.base if is_base_plan(variant) else args.directory / name
            hal = check_hal(folder, variant, args.size)
            plans = plan_hashes(folder)
            if not is_base_plan(variant):
                stored = json.loads((folder/'variant.json').read_text())
                if stored['plan_sha256'] != plans or stored['hal_sha256'] != hal['hal_sha256'] or stored['variant'] != asdict(variant):
                    raise ValueError(f'{name}: compiled artifact mismatch')
            out = args.output / f'{name}-{session}.json'
            if out.exists():
                raise FileExistsError(out)
            call = [sys.executable, HERE/'run.py', 'mpc', '--data', args.data, '--plain', args.plain,
                    '--shares', args.shares, '--worker', args.worker, '--plans', folder/'plans',
                    '--bindings', folder/'binds.json', '--deployment', args.deployment, '--output', out,
                    '--aes', 'bitsliced' if variant.masks == 'split' else 'bitsliced-local',
                    '--worker-env', 'RESIDENT_MASKS='+variant.masks, '--worker-env', 'RESIDENT_ROUTE='+variant.route,
                    '--max-error', '0.02', '--allow-accuracy-failures']
            subprocess.run(call, check=True)
            result = json.loads(out.read_text())
            if result['plan_sha256'] != plans or result['model'] != args.size:
                raise ValueError(f'{name}: measurement used different plans or model')
            check_routes(result, variant)
            audit = {'name': name, 'session': session, **asdict(variant), **hal,
                     'result_sha256': sha(out), 'passed_formal': result['passed_formal'], 'formal': result['formal'],
                     'max_abs_formal': max(r['max_abs'] for r in result['batches'][result['warmup']:]),
                     'p50_ms': result['p50_ms'], 'p95_ms': result['p95_ms'], 'p50_ratio': result['p50_ratio']}
            (args.output/f'{name}-{session}.audit.json').write_text(json.dumps(audit, indent=2)+'\n')
            print(f'{name} session {session}: {result["passed_formal"]}/{result["formal"]} formal batches passed; {out}', flush=True)


def main():
    def absolute(value):
        return Path(value).resolve()

    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='command', required=True)
    comp = sub.add_parser('compile')
    comp.add_argument('--pphlo', type=absolute, help='reuse the annotated PPHLO from this single-forward model')
    measure = sub.add_parser('measure')
    for cmd in (comp, measure):
        cmd.add_argument('--size', choices=LAYERS, required=True)
        cmd.add_argument('--base', type=absolute, required=True, help='compiled baseline with binds.json, model.hal.mlir and plans/')
        cmd.add_argument('--directory', type=absolute, required=True, help='variant plans directory for this model')
        cmd.add_argument('--cases', choices=CASES, nargs='+', required=True)
    for key in ('shares', 'data', 'plain', 'worker', 'deployment', 'output'):
        measure.add_argument('--'+key, type=Path, required=True)
    measure.add_argument('--sessions', type=int, default=1)
    measure.add_argument('--first-session', type=int, default=1, help='first session number to run; even sessions reverse case order')
    args = cli.parse_args()
    if len(set(args.cases)) != len(args.cases) or min(getattr(args, 'sessions', 1), getattr(args, 'first_session', 1)) < 1:
        cli.error('use distinct cases and positive session numbers and counts')
    (compile_cases if args.command == 'compile' else measure_cases)(args)


if __name__ == '__main__':
    main()
