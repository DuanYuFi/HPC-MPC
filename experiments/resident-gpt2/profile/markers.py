"""Map model operators from PPHLO locations to consecutive HAL intervals."""
from bisect import bisect_right
from pathlib import Path
import re

lines=Path('model.pphlo.mlir').read_text().splitlines()
ops={}
positions={}
idx=0
for lineno,line in enumerate(lines,1):
    m=re.match(r'    %(\d+)(?::\d+)? = pphlo\.(\w+)',line)
    if m:
        idx=int(m[1])
        ops[idx]=m[2]
    positions[lineno]=idx
dots=[i for i,v in ops.items() if v=='dot']
assert len(dots)==500
bounds={0:'setup'}
def first(start,end,op):
    return next(i for i in range(start,end) if ops.get(i)==op)
def projection(i):
    start=i
    while ops.get(start-1) in ('reshape','transpose'):start-=1
    return start
for t in range(10):
    emb,*layers,head=dots[50*t:50*t+50]
    begin=44 if t==0 else first(dots[50*t-1]+1,emb,'concatenate')+1
    bounds[begin]='embedding'
    iota=first(emb+1,layers[0],'iota')
    bounds[iota]='setup'
    bounds[first(iota,layers[0],'custom_call')+1]='norm'
    for i in range(0,48,4):
        qkv,att,up,down=layers[i:i+4]
        bounds[projection(qkv)]='qkv'
        bounds[first(qkv+1,att,'add')+1]='qk'
        qk=first(qkv,att,'dot_general')
        bounds[first(qk+1,att,'slice')]='softmax'
        exp=first(qk,att,'exponential')
        bounds[first(exp,att,'divide')+1]='pv'
        # The reshape immediately before the output projection merges heads.
        bounds[att]='att_out'
        if ops[att-1]=='transpose' and ops[att-2]=='reshape':bounds[att-1]='att_out'
        for dense in (att,down):
            bias=first(dense+1,dense+8,'add')
            res=first(bias+1,bias+8,'add')
            bounds[res]='residual'
            bounds[res+1]='norm'
        bounds[projection(up)]='mlp_up'
        bounds[first(up+1,down,'custom_call')]='gelu'
        bounds[projection(down)]='mlp_down'
    bounds[projection(head)]='lm'
    bounds[head+1]='decode'
keys=sorted(bounds)
hal=Path('../model.hal.mlir').read_text()
locs=dict((int(i),int(n)) for i,n in re.findall(r'#loc(\d+) = loc\("<stdin>":(\d+):\d+\)',hal))
labels=[]
out=[]
for line in hal.splitlines():
    if re.match(r'^    %\d+ =',line):
        n=positions[locs[int(re.search(r'loc\(#loc(\d+)\)',line)[1])]]
        label=bounds[keys[bisect_right(keys,n)-1]]
    elif line.startswith('    return '):label='reveal'
    else:
        out.append(line)
        continue
    if not labels or label!=labels[-1]:
        k=len(labels)
        out.append(f'    %marker{k} = "hal.constant"() <{{value = dense<{9000000000+k}> : tensor<i64>}}> : () -> tensor<i64>')
        labels.append(label)
    out.append(line)
Path('tag.mlir').write_text('\n'.join(out)+'\n')
Path('labels.txt').write_text('\n'.join(labels)+'\n')
