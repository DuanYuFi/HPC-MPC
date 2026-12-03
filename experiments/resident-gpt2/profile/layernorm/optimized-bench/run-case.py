"""Run one case in an isolated deployment with the stock resident fixture."""
import argparse
import json
from pathlib import Path
import subprocess


def run(args):
    case = args.output.resolve()
    template = args.template.resolve()
    case.mkdir()
    (case/'worker').symlink_to(args.worker.resolve())
    (case/'plans').symlink_to((args.compiled/'plans').resolve())
    dest = case/'three'
    dest.mkdir()
    (dest/'parties.toml').symlink_to(template/'three/parties.toml')
    config = json.loads((template/'three/compose.json').read_text())
    for rank in (1,2,3):
        party = dest/f'P{rank}'
        for name in ('plan','results','jobs'):
            (party/name).mkdir(parents=True)
        for mount in ('inputs','resident'):
            old=template/'three'/f'P{rank}'/mount
            if old.exists():
                (party/mount).symlink_to(old)
        # The plan directory is bind-mounted; symlinks outside it are not visible.
        (party/'plan/generate.mplan').write_bytes((case/f'plans/P{rank}.mplan').read_bytes())
        vols=config['services'][f'p{rank}']['volumes']
        config['services'][f'p{rank}']['volumes']=[v.replace(str(template),str(case)) for v in vols]
    (dest/'P2/plan/bounds.txt').write_bytes((args.compiled/'mapping/bounds.txt').read_bytes())
    (dest/'compose.json').write_text(json.dumps(config))
    runner = (Path(__file__).resolve().parents[3] / 'mpc.py').read_text()
    # Keep original numerical checks and the first two warmups.
    runner=runner.replace("'residentgpt2'", repr('optln' + case.name))
    assert 'range(22)' in runner and 'len(rows)==22' in runner
    runner=runner.replace('range(22)','range(12)').replace('len(rows)==22','len(rows)==12')
    (case/'run.py').write_text(runner)
    subprocess.run([args.python,case/'run.py',args.fixture.resolve()],cwd=case,check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('output','compiled','template','worker','fixture','python'):
        p.add_argument('--'+key, required=True, type=Path)
    run(p.parse_args())
