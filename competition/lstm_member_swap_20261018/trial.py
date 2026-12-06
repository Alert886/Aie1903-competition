"""Registered CPU-only pure-member replacement and paired-difference DEV study."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
DEV=[720,864,1008];ALPHAS=[.25,.5,1.];EPS=1e-8;KEYS=['MAE','RMSE','MAPE','M3','M6']
PATHS={'B':'lstm_refine_20261018/runs/cache_final/head09_alpha0p25',
 'E':'lstm_accuracy_next/runs/final/ensemble/equal_average',
 'P':'lstm_accuracy_next/runs/final/member0/equal_average',
 'Q':'lstm_accuracy_next/runs/final/member1/equal_average',
 'N':'lstm_accuracy_next/runs/final/member2/equal_average',
 'S':'lstm_shapelevel_next/runs/final/candidate0/equal_average',
 'R':'lstm_lowrank_20261018/runs/development_mean/orthogonal_0p3_step100_three_seed_mean',
 'C':'lstm_lowrank_20261018/runs/development_mean/none_step100_three_seed_mean',
 'I':'lstm_lowrank_20261018/runs/development_mean/isotropic_0p3_step100_three_seed_mean'}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stamp():return {p:sha(ROOT/p) for p in ['trial.py','checks.py','audit.py','protocol.json']}
def identifier(route,member,alpha):return f'{route}_{member}_a{str(alpha).replace(".","p")}'
def recipes():
    rows=[{'id':'B','route':'B','member':'B','alpha':0.,'diagnostic_only':True}]
    for alpha in ALPHAS:
        for route,member in [('A','R'),('D','R'),('A','C'),('A','I'),('D','I')]:
            rows.append({'id':identifier(route,member,alpha),'route':route,'member':member,'alpha':alpha,'diagnostic_only':member!='R'})
    return rows
def compose(source,row):
    if row['route']=='B':return source['B'].copy(),0
    reference='N' if row['route']=='A' else 'C'
    raw=source['B']+.525*row['alpha']*(source[row['member']]-source[reference])
    count=int((raw<0).sum());pred=np.maximum(raw,0) if row['route']=='D' else raw
    assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
    return pred,count
def register():
    assert not (ROOT/'protocol.json').exists()
    evidence=read(ROOT/'research/member_lineage.json');draft=read(ROOT/'protocol_draft.json')
    for name,h in evidence['input_hashes'].items():assert sha(PROJECT/name)==h
    p={**draft,'status':'Registered fixed CPU DEV study; no GPU or CONF authorized','created_epoch':time.time(),'score_authorized':True,
       'recipes':recipes(),'source_paths':PATHS,'sources_manifest':evidence['input_hashes'],'data_fingerprint':evidence['old_normal'][0]['data'],
       'data':{'train':'lstm_scratch/data/cell_217_train.csv','test':'lstm_scratch/data/cell_217_test.csv'},
       'draft_sha256':sha(ROOT/'protocol_draft.json'),'origin_guard':'Prediction loader only permits720,864,1008; no CONF CLI',
       'ranking':'five mean metrics first, lower overall ratio, lower worst ratio, smaller alpha, lexical id',
       'replay_scope':'Frozen source-prediction replay only; no new training or claim to rerun constituent-model future-invariance.'}
    # Resolve actual template name from the original model Data metadata without importing training.
    template=PROJECT/p['data']['test']
    if not template.exists():
        options=[x for x in (PROJECT/'lstm_scratch/data').glob('*.csv') if x.name!='cell_217_train.csv']
        assert len(options)==1; p['data']['test']=str(options[0].relative_to(PROJECT)).replace('\\','/')
    p['data_sha256']={name:sha(PROJECT/name) for name in p['data'].values()}
    assert p['data_sha256'][p['data']['train']]==p['data_fingerprint']['train_sha256']
    assert p['data_sha256'][p['data']['test']]==p['data_fingerprint']['test_sha256']
    p['source_prediction_sha256']={f'{path}/{o}.npy':sha(PROJECT/path/f'{o}.npy') for path in PATHS.values() for o in DEV}
    p['inherited_prefix_check_sha256']={'lstm_lowrank_20261018/runs/audit_cuda.json':sha(PROJECT/'lstm_lowrank_20261018/runs/audit_cuda.json')}
    write(ROOT/'protocol.json',p);write(ROOT/'runs/registration.json',{'created_epoch':time.time(),'sources':stamp()})
    print(json.dumps({'protocol_sha256':sha(ROOT/'protocol.json'),'registration_sha256':sha(ROOT/'runs/registration.json')}))
def validate():
    p=read(ROOT/'protocol.json');assert p['recipes']==recipes() and p['source_paths']==PATHS
    assert read(ROOT/'runs/registration.json')['sources']==stamp()
    for mapping in [p['sources_manifest'],p['data_sha256'],p['source_prediction_sha256'],p['inherited_prefix_check_sha256']]:
        for n,h in mapping.items():assert sha(PROJECT/n)==h,n
    return p
def sources(origin,protocol):
    assert origin in DEV,'This registered stage forbids CONF/final prediction access'
    out={}
    for name,path in PATHS.items():
        key=f'{path}/{origin}.npy';assert key in protocol['source_prediction_sha256']
        p=PROJECT/key;assert sha(p)==protocol['source_prediction_sha256'][key]
        out[name]=np.load(p,allow_pickle=False).astype(np.float64)
        assert out[name].shape==(289,217) and np.isfinite(out[name]).all() and (out[name]>=0).all()
    return out
def metrics(y,p):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64);assert y.shape==p.shape==(289,217) and (y>0).all()
    a=np.abs(p-y);three=y>=300000;six=y>=1000000
    return np.array([a.mean(),np.sqrt(np.mean(a*a)),100*np.mean(a/y),100*np.mean(a[three]/y[three]),100*np.mean(a[six]/y[six])])
def describe(r):
    return {'mean_ratio':float(r.mean()),'mean_gain_percent':float(100*(1-r.mean())),
       'mean_metric_gain_percent':dict(zip(KEYS,(100*(1-r.mean(0))).tolist())),
       'improved_metrics':int((r.mean(0)<1-EPS).sum()),'winning_windows':int((r.mean(1)<1-EPS).sum()),
       'worst_metric_regression_percent':float(100*(r.max()-1)),'ratios':r.tolist()}
def eligible(row):
    v=row['comparisons']['bestpure']
    primary=v['mean_ratio']<1-EPS and v['improved_metrics']>=4 and v['winning_windows']>=2 and np.max(v['ratios'])<=1.02+EPS
    c=row['comparisons']['matched_no_regularizer']
    paired=row['route']!='A' or (c['mean_ratio']<1-EPS and c['winning_windows']>=2 and np.max(c['ratios'])<=1.02+EPS)
    return not row['diagnostic_only'] and primary and paired
def select():
    started=time.perf_counter();p=validate();assert not (ROOT/'runs/frozen.json').exists()
    checks=read(ROOT/'runs/cpu_checks.json');assert checks['passed'] and checks['sources']==stamp()
    # Only the three fixed DEV label slices are used; later rows are not even loaded.
    frame=pd.read_csv(PROJECT/p['data']['train'],nrows=max(DEV)+289);assert frame.columns[1:].tolist()==p['data_fingerprint']['columns']
    data=frame.iloc[:,1:].to_numpy(dtype=np.float64)
    all_sources={o:sources(o,p) for o in DEV};truth={o:data[o:o+289] for o in DEV};predictions={};scores={};clipcounts={};rows=[]
    for recipe in recipes():
        rid=recipe['id'];predictions[rid]={};clipcounts[rid]={};perfold=[]
        for origin in DEV:
            value,clipped=compose(all_sources[origin],recipe);predictions[rid][origin]=value;clipcounts[rid][str(origin)]=clipped
            perfold.append(metrics(truth[origin],value))
            out=ROOT/f'runs/dev_predictions/{rid}/{origin}.npy';out.parent.mkdir(parents=True,exist_ok=True);np.save(out,value)
        scores[rid]=np.stack(perfold)
    pure9=np.stack([metrics(truth[o],all_sources[o]['E']) for o in DEV])
    for recipe in recipes():
        i=recipe['id'];route=recipe['route'];alpha=recipe['alpha']
        control=identifier('A','C',alpha) if route=='A' else 'B'
        isotropic=identifier(route,'I',alpha) if route in ['A','D'] else 'B'
        refs={'bestpure':scores['B'],'pure9':pure9,'matched_no_regularizer':scores[control],'matched_isotropic':scores[isotropic]}
        row={**recipe,'comparisons':{name:describe(scores[i]/value) for name,value in refs.items()},'clipped_points':clipcounts[i],
             'paired_control_id':control,'isotropic_control_id':isotropic,'prediction_sha256':{str(o):sha(ROOT/f'runs/dev_predictions/{i}/{o}.npy') for o in DEV}}
        row['eligible']=eligible(row);rows.append(row)
    standalone={name:{ref:describe(np.stack([metrics(truth[o],all_sources[o][name]) for o in DEV])/value) for ref,value in {'bestpure':scores['B'],'pure9':pure9}.items()} for name in ['N','R','C','I']}
    ranking=sorted([row for row in rows if row['eligible']],key=lambda x:(x['comparisons']['bestpure']['improved_metrics']!=5,x['comparisons']['bestpure']['mean_ratio'],x['comparisons']['bestpure']['worst_metric_regression_percent'],x['alpha'],x['id']))
    write(ROOT/'runs/all_dev_results.json',rows);write(ROOT/'runs/standalone_diagnostics.json',standalone)
    freeze={'created_epoch':time.time(),'sources':stamp(),'development_only':True,'ranking':[r['id'] for r in ranking],'candidates':ranking[:1],
        'source_prediction_sha256':p['source_prediction_sha256'],'all_dev_results_sha256':sha(ROOT/'runs/all_dev_results.json'),
        'requires_parent_confirmation_authorization':True,'CONF_read':False,'GPU_used':False,'CPU_seconds':time.perf_counter()-started}
    write(ROOT/'runs/frozen.json',freeze)
    print(json.dumps({'candidate_count':6,'diagnostic_count':10,'selected':[r['id'] for r in ranking[:1]],'CPU_seconds':freeze['CPU_seconds']}))
def replay(identifier,origin,output):
    p=validate();f=read(ROOT/'runs/frozen.json');assert f['sources']==stamp() and origin in DEV
    recipe=next(r for r in recipes() if r['id']==identifier);value,_=compose(sources(origin,p),recipe)
    row=next(r for r in read(ROOT/'runs/all_dev_results.json') if r['id']==identifier)
    saved=ROOT/f'runs/dev_predictions/{identifier}/{origin}.npy';assert sha(saved)==row['prediction_sha256'][str(origin)]
    np.testing.assert_array_equal(value,np.load(saved,allow_pickle=False));target=Path(output);assert target.suffix=='.npy' and not target.exists()
    target.parent.mkdir(parents=True,exist_ok=True);np.save(target,value);print(json.dumps({'exact_replay':True,'sha256':sha(target),'shape':list(value.shape)}))
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('mode',choices=['register','select','replay']);q.add_argument('--id');q.add_argument('--origin',type=int,choices=DEV);q.add_argument('--output');v=q.parse_args()
    if v.mode=='replay':replay(v.id,v.origin,v.output)
    else:globals()[v.mode]()
