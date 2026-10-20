"""Independent NumPy audit; no import of the selection or training implementation."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent;DEV=[720,864,1008];EPS=1e-8;KEYS=['MAE','RMSE','MAPE','M3','M6']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def metric(y,p):
    d=p.astype(np.float64)-y;e=np.abs(d);three=y>=3e5;six=y>=1e6
    return np.array([np.sum(e)/e.size,np.linalg.norm(d)/np.sqrt(d.size),100*np.sum(e/y)/e.size,100*np.sum(e[three]/y[three])/three.sum(),100*np.sum(e[six]/y[six])/six.sum()])
def compare(r,v):
    np.testing.assert_allclose(r,v['ratios'],rtol=1e-12,atol=1e-14)
    assert abs(r.mean()-v['mean_ratio'])<1e-12 and abs((1-r.mean())*100-v['mean_gain_percent'])<1e-9
    np.testing.assert_allclose((1-r.mean(0))*100,[v['mean_metric_gain_percent'][k] for k in KEYS],rtol=1e-10,atol=1e-9)
    assert v['improved_metrics']==int((r.mean(0)<1-EPS).sum()) and v['winning_windows']==int((r.mean(1)<1-EPS).sum())
    assert abs((r.max()-1)*100-v['worst_metric_regression_percent'])<1e-9
def main():
    p=read(ROOT/'protocol.json');reg=read(ROOT/'runs/registration.json');f=read(ROOT/'runs/frozen.json');rows=read(ROOT/'runs/all_dev_results.json')
    assert f['sources']==reg['sources'] and f['development_only'] and not f['CONF_read'] and not f['GPU_used']
    for name,h in reg['sources'].items():assert sha(ROOT/name)==h
    for key in ['sources_manifest','data_sha256','source_prediction_sha256']:
        for name,h in p[key].items():assert sha(PROJECT/name)==h
    assert sha(ROOT/'runs/all_dev_results.json')==f['all_dev_results_sha256']
    frame=pd.read_csv(PROJECT/p['data']['train'],nrows=1297);assert frame.columns[1:].tolist()==p['data_fingerprint']['columns'];y=frame.iloc[:,1:].to_numpy(dtype=np.float64)
    assert len(rows)==16 and sum(not x['diagnostic_only'] for x in rows)==6
    src={o:{name:np.load(PROJECT/path/f'{o}.npy',allow_pickle=False).astype(np.float64) for name,path in p['source_paths'].items()} for o in DEV};scores={};replay_count=0
    for row in rows:
        recipe=next(r for r in p['recipes'] if r['id']==row['id'])
        for key in recipe:assert recipe[key]==row[key]
        ss=[]
        for o in DEV:
            z=src[o];a=.525*row['alpha']
            if row['route']=='B':expected=z['B'].copy();clipped=0
            else:
                ref='N' if row['route']=='A' else 'C';unclipped=z['B']+a*(z[row['member']]-z[ref]);clipped=int((unclipped<0).sum())
                expected=np.maximum(unclipped,0) if row['route']=='D' else unclipped
            path=ROOT/f'runs/dev_predictions/{row["id"]}/{o}.npy';assert sha(path)==row['prediction_sha256'][str(o)]
            np.testing.assert_array_equal(expected,np.load(path,allow_pickle=False));assert row['clipped_points'][str(o)]==clipped
            ss.append(metric(y[o:o+289],expected));replay_count+=1
        scores[row['id']]=np.stack(ss)
    pure9=np.stack([metric(y[o:o+289],src[o]['E']) for o in DEV]);n=0;ranking=[]
    for row in rows:
        rr={'bestpure':scores['B'],'pure9':pure9,'matched_no_regularizer':scores[row['paired_control_id']],'matched_isotropic':scores[row['isotropic_control_id']]}
        for name,ref in rr.items():compare(scores[row['id']]/ref,row['comparisons'][name]);n+=1
        x=scores[row['id']]/scores['B'];c=scores[row['id']]/rr['matched_no_regularizer']
        yes=not row['diagnostic_only'] and x.mean()<1-EPS and (x.mean(0)<1-EPS).sum()>=4 and (x.mean(1)<1-EPS).sum()>=2 and x.max()<=1.02+EPS
        yes=yes and (row['route']!='A' or (c.mean()<1-EPS and (c.mean(1)<1-EPS).sum()>=2 and c.max()<=1.02+EPS))
        assert row['eligible']==bool(yes)
        if yes:ranking.append(row)
    ranking.sort(key=lambda x:(x['comparisons']['bestpure']['improved_metrics']!=5,x['comparisons']['bestpure']['mean_ratio'],x['comparisons']['bestpure']['worst_metric_regression_percent'],x['alpha'],x['id']))
    assert f['ranking']==[r['id'] for r in ranking] and [r['id'] for r in f['candidates']]==[r['id'] for r in ranking[:1]]
    for name,v in read(ROOT/'runs/standalone_diagnostics.json').items():
        score=np.stack([metric(y[o:o+289],src[o][name]) for o in DEV])
        for ref,val in {'bestpure':scores['B'],'pure9':pure9}.items():compare(score/val,v[ref]);n+=1
    result={'passed':True,'audit_source_sha256':sha(__file__),'protocol_sha256':sha(ROOT/'protocol.json'),'frozen_sha256':sha(ROOT/'runs/frozen.json'),'rows':16,'comparisons':n,'exact_prediction_replays':replay_count,'selected':[r['id'] for r in ranking[:1]],'CONF_read':False,'GPU_used':False,'training_and_selection_modules_imported':False}
    (ROOT/'runs/independent_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
