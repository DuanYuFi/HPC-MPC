"""Check every sampled decoded full-logit tensor against its FP32 reference."""
import argparse
import json
from pathlib import Path

import numpy as np


def check(case, reference):
    reference_logits=reference['logits'].astype(np.float64)
    rows=json.loads((case/'mpc.json').read_text())
    results=[]
    for i,row in enumerate(rows):
        result=np.fromfile(case/f'three/P2/results/out{i}.bin',np.float32)
        assert result.size==reference_logits.size+17
        np.testing.assert_array_equal(result[:17],reference['ids'].ravel())
        logits=result[17:].reshape(reference_logits.shape)
        errors=np.abs(logits.astype(np.float64)-reference_logits)
        assert np.isfinite(errors).all() and abs(errors.max()-row['max_abs'])<2e-5
        results.append(dict(request=i,max_abs=float(errors.max()),mae=float(errors.mean()),
                            rmse=float(np.sqrt(np.mean(errors**2))),
                            top1_matched_positions=int((logits.argmax(-1)==reference_logits.argmax(-1)).sum())))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',type=Path)
    p.add_argument('reference',type=Path)
    args=p.parse_args()
    with np.load(args.reference) as ref:
        print(json.dumps(check(args.case,ref),indent=2))
