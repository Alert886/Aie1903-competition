"""Rebuild a frozen joint candidate from hash-verified upstream forecasts."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joint
ROOT=joint.ROOT;b=joint.b

def main(name,out,origin=1728):
    frozen=b.read(ROOT/'runs/frozen.json');binding=b.read(ROOT/'confirmation_binding.json')
    assert frozen['source_sha256']==b.sha(ROOT/'joint.py')
    assert frozen['protocol_sha256']==b.sha(ROOT/'protocol.json')
    assert binding['frozen_sha256']==b.sha(ROOT/'runs/frozen.json')
    recipe=next(r for r in frozen['selected'] if r['name']==name)
    base,d,names,_=joint.design(recipe['family'],recipe['groups'],origin,binding)
    assert names==recipe['feature_names']
    pred=np.maximum(base+d@np.array(recipe['coefficients']),0)
    folder='final' if origin==1728 else 'development' if origin in b.DEV else 'confirmation'
    np.testing.assert_array_equal(pred,np.load(ROOT/f'runs/{folder}/{name}/{origin}.npy'))
    data=b.Data();df=pd.DataFrame(pred,columns=data.columns)
    df.insert(0,'timestamp',data.timestamps[origin:origin+289]);assert df.shape==(289,218) and np.isfinite(pred).all() and (pred>=0).all()
    out.parent.mkdir(parents=True,exist_ok=True);df.to_csv(out,index=False)
    b.write(out.with_suffix('.json'),dict(recipe=name,origin=origin,sha256=b.sha(out),rows=289,target_columns=217,
        mode='Rebuild from verified upstream model predictions. For raw-data inference see upstream model commands.',
        frozen_sha256=b.sha(ROOT/'runs/frozen.json'),submitted=False))
    print('PREDICTION_VERIFIED',name,out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',default='pure_g3_p0.1');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--origin',type=int,choices=b.ALL+[1728],default=1728);a=p.parse_args();main(a.candidate,a.out,a.origin)
