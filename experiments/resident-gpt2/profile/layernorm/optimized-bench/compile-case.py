"""Compile and map one paired benchmark variant from the same ten-step PPHLO."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def build(args):
    dest = args.output.resolve()
    dest.mkdir()
    repo = args.repo.resolve()
    exp = repo / 'experiments/resident-gpt2/profile'
    sys.path.insert(0, str(args.python_src or repo / 'src'))
    from plan_set import publish_set
    profile = json.loads((repo / 'src/pphlo_to_hal/protocols/aby3.json').read_text())
    optional = {'division': 'round_div_pp', 'rsqrt': 'rsqrt_factors_b'}
    kernels = {k['kernel'] for k in profile['kernels']}
    assert set(optional.values()) <= kernels
    excluded = {v for k,v in optional.items() if args.case not in (k,'both')}
    profile['kernels'] = [k for k in profile['kernels'] if k['kernel'] not in excluded]
    capability = dest / 'profile.json'
    capability.write_text(json.dumps(profile))
    source = args.pphlo.resolve()
    hal = dest/'model.hal.mlir'
    opt, compiler = args.opt.resolve(), args.compiler.resolve()
    with source.open('rb') as f:
        subprocess.run([opt,'-','--protocol',capability,'-o',hal],stdin=f,check=True)
    tag = dest/'mapping'
    tag.mkdir()
    (tag/'model.pphlo.mlir').symlink_to(source)
    previous = Path.cwd()
    os.chdir(tag)
    try:
        # Reuse the published mapping, refining just the two selected PPHLO operations.
        script = (exp/'markers.py').read_text()
        line = '        label=bounds[keys[bisect_right(keys,n)-1]]'
        assert script.count(line) == 1
        script = script.replace(line,line + '''
        if label == 'norm' and ops[n] in ('divide', 'rsqrt'):
            label = 'norm_' + ops[n]
''')
        exec(compile(script,str(exp/'markers.py'),'exec'),{})
    finally:
        os.chdir(previous)
    for path,folder in [(hal,dest/'raw'),(tag/'tag.mlir',tag/'tag')]:
        folder.mkdir()
        subprocess.run([compiler,path,folder,capability],check=True)
    subprocess.run([args.mapper.resolve()], cwd=tag,check=True)
    publish_set(dest/'raw',dest/'staged',dest/'plans')
    bounds = [l.split() for l in (tag/'bounds.txt').read_text().splitlines()]
    assert sum(k=='norm_rsqrt' for _,k in bounds)==250
    assert sum(k=='norm_divide' for _,k in bounds)==500
    manifest = {'pphlo_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                'hal_sha256':hashlib.sha256(hal.read_bytes()).hexdigest(),
                'raw_P2_commands':int(bounds[-1][0]),
                'profile_sha256':hashlib.sha256(capability.read_bytes()).hexdigest(),
                'plans_sha256':{p.stem:hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (dest/'plans').glob('*.mplan')}}
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('case',choices=['baseline','rsqrt','division','both'])
    for name in ['repo','pphlo','opt','compiler','mapper','output']:
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--python-src',type=Path)
    build(cli.parse_args())
