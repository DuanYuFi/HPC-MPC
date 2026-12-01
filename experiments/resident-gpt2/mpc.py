"""Run the resident-share request with three single-worker Compose services."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def run(base, work):
    sys.path.insert(0, str(work.parents[1]/'src'))
    from party_jobs import collect_timings
    dest = base/'three'
    compose = ['docker','compose','-p','residentgpt2','-f',str(dest/'compose.json')]
    config = json.loads((dest/'compose.json').read_text())
    for rank in (1,2,3):
        p = dest/f'P{rank}'
        local = p/'plan/generate.mplan'
        if not local.exists():
            os.link(base/f'plans/P{rank}.mplan', local)
        service = config['services'][f'p{rank}']
        for mount in [f'{p}/resident:/resident:ro', f'{base}/worker:/opt/gpu-mpc/build/me/plan-worker:ro']:
            if mount not in service['volumes']:
                service['volumes'].append(mount)
        jobs = [dict(inputs='/private') if rank<=2 else {} for _ in range(22)]
        if rank==2:
            for i, job in enumerate(jobs):
                job['output']=f'/results/out{i}.bin'
        (p/'jobs/run.json').write_text(json.dumps(jobs))
    (dest/'compose.json').write_text(json.dumps(config))
    try:
        subprocess.run([*compose,'up','-d','--pull','never'],check=True)
        workers=[]
        for rank in (1,2,3):
            with (base/f'P{rank}.log').open('w') as log:
                workers.append(subprocess.Popen([*compose,'exec','-T',f'p{rank}','./me','/plan/generate.mplan',
                    '--config','/etc/parties.toml','--batch-manifest','/jobs/run.json','--timings',
                    '/results/run.timing','--timeout','1000'],stdout=log,stderr=log))
        statuses=[p.wait() for p in workers]
        if any(statuses):
            raise RuntimeError(statuses)
        paths=[dest/f'P{i}/results/run.timing' for i in (1,2,3)]
        stats=collect_timings(paths,0,0,set())
        rows=stats['batches']
        assert len(rows)==22
        ref=np.load(work/'plain-output.npz')
        for i,r in enumerate(rows):
            windows=r['worker_host_windows_ns']
            r['ms']=(windows[1][1]-min(a for a,b in windows))/1e6
            packed=np.fromfile(dest/f'P2/results/out{i}.bin',np.float32)
            ids=packed[:17].reshape(1,17)
            logits=packed[17:].reshape(1,16,50257)
            assert np.array_equal(ids,ref['ids']) and np.isfinite(logits).all()
            assert r['prg_blocks']>0 and r['prg_base']==i*r['prg_blocks']
            r.update(ids=ids.astype(int).tolist(), max_abs=float(np.abs(logits-ref['logits']).max()))
        (base/'mpc.json').write_text(json.dumps(rows,indent=2)+'\n')
    finally:
        subprocess.run([*compose,'down','--volumes'],check=True)


if __name__=='__main__':
    run(Path.cwd(),Path(sys.argv[1]).resolve())
