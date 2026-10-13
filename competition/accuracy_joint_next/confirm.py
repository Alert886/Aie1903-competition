"""One fixed confirmation after joint DEV coefficients and upstream models freeze."""
from pathlib import Path
import argparse,time
import numpy as np
import pandas as pd
import joint
ROOT=joint.ROOT;PARENT=joint.PARENT;b=joint.b

def main(manifest):
    frozen=b.read(ROOT/'runs/frozen.json');binding=b.read(ROOT/'dev_binding.json')
    assert frozen['source_sha256']==b.sha(ROOT/'joint.py')
    assert frozen['protocol_sha256']==b.sha(ROOT/'protocol.json') and frozen['dev_binding_sha256']==b.sha(ROOT/'dev_binding.json')
    assert not (ROOT/'runs/confirmation.json').exists()
    new=b.read(manifest)['candidates']
    assert [x['name'] for x in new]==[x['name'] for x in binding['candidates']]
    allowed=set(map(str,b.CONFIRM+[1728]))
    for original,extra in zip(binding['candidates'],new):
        assert original['family']==extra['family'] and original['upstream_frozen_sha256']==extra['upstream_frozen_sha256']
        assert set(extra['predictions'])==allowed
        for info in extra['predictions'].values():
            path=PARENT/info['path'];assert path.resolve().is_relative_to(PARENT.resolve()) and b.sha(path)==info['sha256']
        original['predictions'].update(extra['predictions'])
    b.write(ROOT/'confirmation_binding.json',{'candidates':binding['candidates'],'source_sha256':b.sha(__file__),
        'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),'created_unix':time.time()})
    rows=[];data=b.Data()
    for recipe in frozen['selected']:
        name=recipe['name'];ps={}
        for origin in b.ALL+[1728]:
            base,d,names,_=joint.design(recipe['family'],recipe['groups'],origin,binding)
            assert names==recipe['feature_names']
            pred=np.maximum(base+d@np.array(recipe['coefficients']),0)
            assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
            if origin in b.DEV:
                np.testing.assert_array_equal(pred,np.load(ROOT/f'runs/development/{name}/{origin}.npy'))
            else:
                folder=ROOT/('runs/final' if origin==1728 else 'runs/confirmation')/name
                folder.mkdir(parents=True,exist_ok=True);np.save(folder/f'{origin}.npy',pred)
            ps[origin]=pred
        row={'name':name,'all_six':joint.known.report(ps,b.ALL),'confirmation_only':joint.known.report(ps,b.CONFIRM)}
        folder=ROOT/'runs/final'/name
        df=pd.DataFrame(ps[1728],columns=data.columns);df.insert(0,'timestamp',data.timestamps[1728:]);df.to_csv(folder/'candidate.csv',index=False)
        row['csv_sha256']=b.sha(folder/'candidate.csv');rows.append(row)
        print('JOINT_CONFIRM',name,row['all_six']['current'],flush=True)
    b.write(ROOT/'runs/confirmation.json',{'results':rows,'source_sha256':b.sha(__file__),'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),
        'binding_sha256':b.sha(ROOT/'confirmation_binding.json'),'submitted':False,'repeated_historical_windows':True})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,required=True);a=parser.parse_args();main(a.manifest)
