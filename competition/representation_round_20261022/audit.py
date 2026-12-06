"""Independently recompute development metrics from saved prediction arrays."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
P=R.parent
sys.path.insert(0,str(P/'mechanism_round_20261020'))
import evaluation as ev

def metrics(y,p):
    e=abs(y-p)
    out=[e.mean(),np.sqrt(np.mean((y-p)**2)),np.mean(e/y)*100]
    for t in [300000,1000000]:
        mask=y>=t;out.append(np.mean(e[mask]/y[mask])*100)
    return np.asarray(out)

def main():
    ev.verify_baseline()
    y=pd.read_csv(P/'lstm_scratch/data/cell_217_train.csv',nrows=1297).iloc[:,1:].to_numpy(float)
    baseline={o:metrics(y[o:o+289],ev.load(ev.BASE/f'{o}.npy')) for o in ev.DEV}
    reports=[];bindings={}
    for folder in ['foundation_coordinates_20261022','foundation_composition_20261022','representation_joint_20261022']:
        root=P/folder
        reg=ev.read(root/'source_registration.json')
        assert ev.sha(root/'protocol.json')==reg['protocol_sha256']
        for name,h in reg['sources'].items():assert ev.sha(P/name)==h,name
        dev=ev.read(root/'runs/development.json')
        rows=dev['rows']+dev['controls']
        maximum=0.
        for row in rows:
            ratios=[]
            for o in ev.DEV:
                item=row['predictions'][str(o)];path=P/item['path']
                assert ev.sha(path)==item['sha256']
                ratios.append(metrics(y[o:o+289],ev.load(path))/baseline[o])
            rr=np.asarray(ratios)
            maximum=max(maximum,float(abs(rr-np.asarray(row['current']['ratios'])).max()))
            np.testing.assert_allclose(rr,row['current']['ratios'],rtol=0,atol=1e-12)
            assert ev.summarize_ratios(rr)['eligible']==row['current']['eligible']
        frozen=ev.read(root/'runs/frozen.json')
        best=max(dev['rows'],key=lambda r:r['current']['mean_gain_percent'])
        reports.append(dict(project=folder,fits=len(rows),max_independent_ratio_difference=maximum,best_name=best['name'],best=best['current'],selected=[x['name'] for x in frozen['selected']]))
        for name in ['protocol.json','source_registration.json','runs/development.json','runs/frozen.json']:
            bindings[(root/name).relative_to(P).as_posix()]=ev.sha(root/name)
    ev.write(R/'fusion_audit.json',dict(passed=True,branches=reports,files=bindings,new_confirmation_scoring=False,audit_source_sha256=ev.sha(__file__)))
    print('INDEPENDENT_AUDIT',reports)

if __name__=='__main__':main()
