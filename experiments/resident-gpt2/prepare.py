"""Prepare replicated FM64 shares of the public benchmark fixture before timing."""
import json
import os
from pathlib import Path
import sys
import numpy as np

work, bindings, deploy = map(Path, sys.argv[1:])
for arg in json.loads(bindings.read_text())['arguments']:
    name, pos = arg['name'], arg['position']
    source = work / ('weights' if arg['owner']=='P1' else 'tokens') / (name+'.bin')
    x = np.fromfile(source, dtype=arg['dtype'])
    if x.dtype == np.float32:
        x = np.trunc(x.astype(np.float64)*262144).astype(np.int64)
    x = x.astype(np.uint64)
    assert x.size == np.prod(arg['shape'], dtype=int)
    a,b = (np.frombuffer(os.urandom(x.nbytes),dtype=np.uint64) for _ in range(2))
    components = (a,b,x-a-b)
    for rank in range(3):
        dest = deploy / f'P{rank+1}' / 'resident'
        dest.mkdir(exist_ok=True,parents=True)
        for slot in range(2):
            components[(rank+slot)%3].tofile(dest / f'{2*pos+slot}.bin')
