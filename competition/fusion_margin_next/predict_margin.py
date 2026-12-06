"""Portable CPU prediction from frozen, hash-bound member caches."""
import argparse
from pathlib import Path
import numpy as np
import margin_run as m

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--candidate',type=int,choices=[0,1],default=0)
    p.add_argument('--origin',type=int,default=1728)
    p.add_argument('--seed',choices=['mean','42','1903','2026','equal_average'],default='mean')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();m.assert_source();f=m.read(m.ROOT/'runs/frozen.json')
    assert f['source_sha256']==m.sha(m.__file__) and f['protocol_sha256']==m.sha(m.ROOT/'protocol.json')
    recipe=f['selected'][a.candidate]
    if a.seed=='equal_average':result=np.mean([m.predict(recipe,a.origin,str(s)) for s in m.SEEDS],axis=0)
    else:result=m.predict(recipe,a.origin,a.seed)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.suffix=='.csv':
        assert a.origin==1728,'CSV timestamp template is only for competition forecast.'
        digest=m.csv(result,a.output)
    else:
        assert a.output.suffix=='.npy';np.save(a.output,result);digest=m.sha(a.output)
    print(recipe['name'],a.seed,a.output,'sha256='+digest)

if __name__=='__main__':main()
