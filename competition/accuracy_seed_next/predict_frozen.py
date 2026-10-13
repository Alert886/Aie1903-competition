"""Recompute selected frozen mixture from SHA-verified expert predictions."""
from pathlib import Path
import argparse,sys
import core as c
sys.path.insert(0,str(c.ROOT))
import numpy as np
import pandas as pd

def predict(origin):
    packet=c.read(c.ROOT/'delivery_selection.json');name=packet['selected'];assert name,'This round retained the previous candidate'
    item=next(x for x in packet['candidates'] if x['name']==name);fp=c.PARENT/item['frozen_path']
    assert c.sha(fp)==item['frozen_sha256']
    if item['family']=='objective_blend':
        import joint,objective_blend
        joint.guard();frozen=c.read(c.ROOT/'runs/joint_frozen.json')
        originals=c.read(c.ROOT/'audit_packet.json');members=[]
        for member in objective_blend.NAMES:
            row=next(x for x in originals['candidates'] if x['name']==member)
            members.append(joint.predict(frozen['selected'][row['recipe_index']],origin))
        p=np.mean(members,axis=0)
        np.testing.assert_allclose(p,objective_blend.predict(origin),rtol=1e-12,atol=1e-8)
    elif item['family']=='joint':
        recipe=c.read(fp)['selected'][item['recipe_index']]
        import joint
        joint.guard();p=joint.predict(recipe,origin)
    elif item['family']=='seed':
        recipe=c.read(fp)['selected'][item['recipe_index']]
        import seed_run as r
        r.guard();base,d,names,_=r.design(origin,recipe['family'],recipe['groups']);assert names==recipe['feature_names']
        p=np.maximum(base+d@np.array(recipe['coefficients']),0)
    else:
        recipe=c.read(fp)['selected'][item['recipe_index']]
        sys.path.insert(0,str(c.PARENT/'fusion_regime_next'));import regime_run as r
        r.assert_registered();p=r.predict(recipe,origin)
    info=item['predictions'][str(origin)];expected=c.PARENT/info['path'];assert c.sha(expected)==info['sha256']
    np.testing.assert_allclose(p,np.load(expected,allow_pickle=False),rtol=1e-12,atol=1e-8)
    assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
    return p

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--origin',type=int,choices=c.ALL+[1728],default=1728)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();assert not args.output.exists(),'Choose a new output path'
    p=predict(args.origin);args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.suffix=='.csv':
        assert args.origin==1728;data=c.Data();f=pd.DataFrame(p,columns=data.columns);f.insert(0,'timestamp',data.timestamps[1728:]);f.to_csv(args.output,index=False)
    else:assert args.output.suffix=='.npy';np.save(args.output,p)
    print('VERIFIED_FROZEN',c.sha(args.output))

if __name__=='__main__':main()
