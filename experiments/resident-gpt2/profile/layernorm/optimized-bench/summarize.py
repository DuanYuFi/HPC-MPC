"""Summarize matched Aliyun ten-step sessions; all times are ms per request."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def summary(case):
    records=json.loads((case/'requests.json').read_text())
    phases=[Counter() for row in records]
    counts=[Counter() for row in records]
    for line in (case/'stages.tsv').read_text().splitlines():
        batch,name,ms=line.split()
        i=int(batch)
        if name in ('norm','norm_divide','norm_rsqrt','prg'):
            phases[i][name]+=float(ms)
            counts[i][name]+=1
    assert len(records)==12 and all(c['norm_rsqrt']==250 and c['norm_divide']==500 for c in counts)
    accuracy=json.loads((case/'accuracy.json').read_text())
    assert len(accuracy)==len(records) and all(abs(a['max_abs']-r['max_abs'])<2e-5 for a,r in zip(accuracy,records))
    rows=[]
    for r,c,a in zip(records,phases,accuracy):
        rows.append(dict(**c, pair=c['norm_divide']+c['norm_rsqrt'],
                         layernorm=c['norm']+c['norm_divide']+c['norm_rsqrt'],
                         request=r['ms'], error=r['max_abs'], mae=a['mae'], rmse=a['rmse']))
    assert all(len(r['ids'])==1 and len(r['ids'][0])==17 and r['ids']==records[0]['ids'] for r in records)
    def percentiles(k):
        vals=sorted(r[k] for r in rows[2:])
        return dict(p50=statistics.median(vals),p95=0.45*vals[-2]+0.55*vals[-1],
                    min=vals[0],max=vals[-1])
    count={}
    for line in (case/'counts.tsv').read_text().splitlines():
        phase,k,v=line.split()
        count.setdefault(phase,{})[k]=int(v)
    assert len({r['prg_blocks'] for r in records})==1
    return dict(P2_counts=count, prg_blocks_per_request=records[0]['prg_blocks'],
                mean_formal_mae=statistics.mean(a['mae'] for a in accuracy[2:]),
                min_top1_positions=min(a['top1_matched_positions'] for a in accuracy[2:]),
                metrics={k:percentiles(k) for k in rows[0]},
                formal_pair_ms=[r['pair'] for r in rows[2:]],
                ids=records[0]['ids'][0], formal_requests=len(rows)-2)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('data',type=Path,help='directory containing extracted measurement cases')
    args=cli.parse_args()
    cases={k:summary(args.data/k) for k in ('baseline','division','rsqrt','both')}
    assert len({tuple(case['ids']) for case in cases.values()})==1
    metrics={k:s['metrics'] for k,s in cases.items()}
    gain=metrics['baseline']['pair']['p50']-metrics['both']['pair']['p50']
    print(json.dumps(dict(unit='ms per 10-step request',cases=cases,
             pair_p50_reduction_ms=gain,target_ms=500,passed=(gain>=500)),indent=2))
