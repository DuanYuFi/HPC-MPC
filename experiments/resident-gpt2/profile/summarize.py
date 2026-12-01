"""Aggregate matched phase intervals inside each request before across-request quantiles."""
import csv
import gzip
import json
from pathlib import Path
from collections import defaultdict
from statistics import median,quantiles

base=Path(__file__).resolve().parent
def load(name):
    return json.loads((base/name).read_text())
def stats(xs):
    return {'p50':median(xs),'p95':quantiles(xs,n=100,method='inclusive')[94]}
groups=['prg','resident_copies','embedding','norm','qkv','qk','softmax','pv','att_out','residual','mlp_up','gelu','mlp_down','lm','decode','setup','reveal']
dense=['qkv','att_out','mlp_up','mlp_down']
stages=defaultdict(lambda:defaultdict(float))
counts=defaultdict(int)
with gzip.open(base/'stages.tsv.gz','rt') as f:
    for line in f:
        batch,k,t=line.split()
        counts[int(batch)]+=1
        stages[int(batch)][k]+=float(t)
assert len(stages)==22 and len(set(counts.values()))==1
def summarize(rows):
    keys=list(rows[0])
    return {k:stats([row[k] for row in rows]) for k in keys}
records={}
for name in ['mpc','torch','flax','torch-kernels']:
    raw=load(name+'.json')[2:]
    if name=='mpc':
        rows=[dict(stages[i]) for i in range(2,22)]
        for row,r in zip(rows,raw):row['outside']=r['ms']-sum(row.values())
    else:
        selected=[r for r in raw if r['profile']]
        rows=[dict(r['stages']) for r in selected]
        if name!='torch-kernels':
            for row,r in zip(rows,selected):row['outside']=r['ms']-sum(row.values())
    for row in rows:
        row['total']=sum(row.values())
        row['dense']=sum(row[k] for k in dense)
        if name=='mpc':row['model']=sum(row[k] for k in groups if k not in ('prg','resident_copies','setup','reveal','decode'))
    records[name]=summarize(rows)
    if name!='mpc':records[name]['control_ms']=stats([x['ms'] for x in raw if not x['profile']])
(base/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
