"""Rebuild the frozen regime mixture from verified existing prediction caches."""
from pathlib import Path
import argparse
import numpy as np
import regime_run as r

def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate',type=int,choices=[0,1],default=0)
    p.add_argument('--origin',type=int,default=1728);p.add_argument('--seed',choices=['mean','42','1903','2026','equal_average'],default='mean')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();r.assert_registered()
    frozen=r.read(r.ROOT/'runs/frozen.json');assert frozen['source_sha256']==r.sha(r.__file__)
    assert frozen['protocol_sha256']==r.sha(r.ROOT/'protocol.json') and frozen['inputs_development_sha256']==r.sha(r.ROOT/'inputs_development.json')
    recipe=frozen['selected'][a.candidate]
    pred=np.mean([r.predict(recipe,a.origin,str(seed)) for seed in r.SEEDS],axis=0) if a.seed=='equal_average' else r.predict(recipe,a.origin,a.seed)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.suffix=='.csv':
        assert a.origin==1728;r.export_csv(pred,a.output)
    else:assert a.output.suffix=='.npy';np.save(a.output,pred)
    print('Frozen prediction saved; sha256='+r.sha(a.output))

if __name__=='__main__':main()
