"""Independent coarse temporal forecasting; causal masked ridge and bounded integration."""
from pathlib import Path
import os,sys,json,hashlib,time,argparse
os.environ['OPENBLAS_NUM_THREADS']='4';os.environ['OMP_NUM_THREADS']='4'
sys.dont_write_bytecode=True
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'lstm_scratch'))
from lstm_lab.core import Data,metrics,METRICS
DEV=[720,864,1008];CONF=[576,1152,1439];ALL=sorted(DEV+CONF)
CURRENT=PROJECT/'accuracy_seed_next/runs/objective_blend/equal_average'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def configs():
    return [dict(block=b,target=t,ridge=r,name=f'b{b}_{t}_r{r}') for b in [6,12,24]
            for t in ['arithmetic','geometric'] for r in [10,100]]
def current(o):
    a=np.load(CURRENT/f'{o}.npy',allow_pickle=False)
    assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
    return a
def register():
    assert not (ROOT/'coarse_protocol.json').exists()
    delivery=read(PROJECT/'accuracy_seed_next/delivery_selection.json')
    item=next(x for x in delivery['candidates'] if x['name']=='objective_equal_average')
    write(ROOT/'coarse_protocol.json',dict(created_unix=time.time(),source_sha256=sha(__file__),
        data=Data().fingerprint,baseline=CURRENT.relative_to(PROJECT).as_posix(),
        baseline_hashes={k:v['sha256'] for k,v in item['predictions'].items()},
        development=DEV,confirmation=CONF,configs=configs(),maximum_experts=12,maximum_meta_fits=26,
        training='All past origins from288 at stride12. For output blockj only samples whose end s+(j+1)*block<=cutoff train that head. Each sample feature uses history[:s]. Shared217cell ridge; feature standardization and target intercept use valid training rows only.',
        input='Last288 log1p observations aggregated to block means, centered per cell; same-clock block anchor; day level/spread, recent level/spread, fixed known future clock sin/cos harmonics1/2, and availability. No pretrained model inputs in independent coarse expert.',
        target='Log1p arithmetic mean or mean log1p of future block, minus the corresponding observed previous-day block. Regression on shared standardized inputs; intercept not penalized. Penalty is ridge10/100 added to XTX, not multiplied by n.',
        phase='Blocks anchored to each forecast origin, not civil-clock hours; origin1439 is handled by the same exact indexing. Forecast first288 points only; point289 remains identical to current under expert and calibration increments.',
        integration='Clip log coarse-to-current block-level ratio to +/-log1.5, broadcast within block without changing current within-block relative1p shape. Mix strength[0,.5] and matched global calibration[-.01,.01], both zero at final step. No per-cell or load routing.',
        objectives=['mean five ratios plus0.001 mean square mixture coefficient','maximize minimum five DEV mean gains plus0.001 mean square mixture coefficient'],
        constraints='All15DEV fold metric ratios<=1.02. Minimum-gain objective uses an epigraph; mean objective has no artificial all5 guarantee. Evaluate actual5/4metric retention independently.',
        selection='Eligible means positive average gain>1e-6percent, >halfDEVorigins improve, worst single metric deterioration<=2percent. Prefer5mean improvements at1e-8ratio tolerance, then4. Freeze at most2 distinct predictions: highest average and highest weakest gain within the preferred available tier. Never promote a3metric or no-gain result. Control may win.',
        matched_controls='Two objective fits of the exact same global calibration with no coarse expert; zero calibration at289.',
        accuracy_target_percent=1.,historical_repeatedly_exposed=True,independent_validation=False,
        diagnostic_oracles_not_candidates=True,GPU_used=False,
        previous_diagnostic_sha256=sha(ROOT/'diagnostics_development.json'),
        no_automatic_submission=True))
    write(ROOT/'coarse_environment.json',dict(python=sys.version,numpy=np.__version__,scipy=__import__('scipy').__version__,CPU_threads=4))

def guard():
    p=read(ROOT/'coarse_protocol.json');assert p['source_sha256']==sha(__file__)
    assert p['data']==Data().fingerprint
    return p

def feature_anchor(history,s,b,target):
    assert len(history)==s and s>=288
    history=np.ascontiguousarray(history,dtype=np.float64)
    block=history[-288:].reshape(288//b,b,217)
    z=np.log1p(block).mean(1).T
    center=z.mean(1);spread=z.std(1);centered=z-center[:,None]
    recent=np.log1p(history[-36:]);tail=np.log1p(history[-12:])
    common=np.column_stack([centered,center,spread,recent.mean(0)-center,recent.std(0),
                            tail.mean(0)-center,tail.std(0),np.full(217,np.log1p((s-288)/288))])
    anchor=np.log1p(block.mean(1)).T if target=='arithmetic' else z
    return common,anchor

def head_features(common,anchor,s,j,b):
    # Absolute five-minute position gives known future phase, including1439.
    phase=2*np.pi*((s+j*b+(b-1)/2)%288)/288
    clock=np.tile([np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase)],(217,1))
    return np.column_stack([common,anchor[:,j]-common[:,288//b],clock])

def fit_arrays(values,cutoff,cfg):
    history=np.ascontiguousarray(values[:cutoff],dtype=np.float64)
    b=cfg['block'];B=288//b;origins=np.arange(288,cutoff-b+1,12)
    assert len(origins)>0
    cache={s:feature_anchor(history[:s],s,b,cfg['target']) for s in origins}
    centers=[];scales=[];betas=[];intercepts=[];counts=[];maxlabels=[]
    for j in range(B):
        valid=origins[origins+(j+1)*b<=cutoff]
        assert len(valid)>0
        xs=[];ys=[]
        for s in valid:
            common,anchor=cache[s]
            xs.append(head_features(common,anchor,s,j,b))
            raw=history[s+j*b:s+(j+1)*b]
            target=np.log1p(raw.mean(0)) if cfg['target']=='arithmetic' else np.log1p(raw).mean(0)
            ys.append(target-anchor[:,j])
        x=np.concatenate(xs);y=np.concatenate(ys)
        mu=x.mean(0);sd=np.maximum(x.std(0),.05);z=(x-mu)/sd
        intercept=y.mean();beta=np.linalg.solve(z.T@z+cfg['ridge']*np.eye(z.shape[1]),z.T@(y-intercept))
        centers.append(mu);scales.append(sd);betas.append(beta);intercepts.append(intercept)
        counts.append(len(valid));maxlabels.append(int(valid[-1]+(j+1)*b-1))
    arrays={'centers':np.stack(centers),'scales':np.stack(scales),'betas':np.stack(betas),
            'intercepts':np.array(intercepts),'origin_counts':np.array(counts),'last_label':np.array(maxlabels)}
    assert np.max(arrays['last_label'])<cutoff
    return arrays

def coarse_predict(values,cutoff,cfg,arrays):
    common,anchor=feature_anchor(values[:cutoff],cutoff,cfg['block'],cfg['target']);out=[]
    for j in range(288//cfg['block']):
        x=head_features(common,anchor,cutoff,j,cfg['block'])
        delta=((x-arrays['centers'][j])/arrays['scales'][j])@arrays['betas'][j]+arrays['intercepts'][j]
        # This is a forecast, not a future-data correction. Conservative numerical range only.
        out.append(anchor[:,j]+np.clip(delta,-2,2))
    pred=np.stack(out)
    assert pred.shape==(288//cfg['block'],217) and np.isfinite(pred).all()
    return pred

def expert_dir(cfg,o):return ROOT/f"runs/coarse/{cfg['name']}/{o}"
def train(cfg,o):
    guard();dest=expert_dir(cfg,o)
    if (dest/'complete.json').exists():
        info=read(dest/'complete.json');assert info['source_sha256']==sha(__file__)
        assert sha(dest/'model.npz')==info['model_sha256'] and sha(dest/'coarse_log.npy')==info['prediction_sha256']
        return
    data=Data();start=time.perf_counter();arrays=fit_arrays(data.values,o,cfg)
    prediction=coarse_predict(data.values,o,cfg,arrays);dest.mkdir(parents=True,exist_ok=True)
    np.savez(dest/'model.npz',**arrays);np.save(dest/'coarse_log.npy',prediction)
    with np.load(dest/'model.npz',allow_pickle=False) as state:again=coarse_predict(data.values,o,cfg,dict(state))
    assert np.array_equal(again,prediction)
    write(dest/'complete.json',dict(config=cfg,origin=o,seconds=time.perf_counter()-start,
        source_sha256=sha(__file__),model_sha256=sha(dest/'model.npz'),prediction_sha256=sha(dest/'coarse_log.npy'),
        training_origin_counts=arrays['origin_counts'].tolist(),last_training_labels=arrays['last_label'].tolist(),
        reloaded_exact=True,labels_strictly_before_cutoff=True))
    print('COARSE_TRAIN',cfg['name'],o,round(time.perf_counter()-start,2),flush=True)

def design(o,cfg=None,coarse=None):
    base=current(o);cal=base.copy();cal[288]=0
    if cfg is None:return base,cal[...,None]
    if coarse is None:coarse=np.load(expert_dir(cfg,o)/'coarse_log.npy',allow_pickle=False)
    block=base[:288].reshape(288//cfg['block'],cfg['block'],217)
    ref=np.log1p(block.mean(1)) if cfg['target']=='arithmetic' else np.log1p(block).mean(1)
    ratio=np.clip(coarse-ref,-np.log(1.5),np.log(1.5))
    q=np.expm1(np.log1p(block)+ratio[:,None,:]).reshape(288,217)
    delta=np.zeros_like(base);delta[:288]=q-base[:288]
    return base,np.stack([delta,cal],axis=-1)

class Scores:
    def __init__(self,y,base,d):
        self.ref=np.stack([[metrics(a,p)[k] for k in METRICS] for a,p in zip(y,base)])
        self.y=y.reshape(3,-1)/1e6;self.base=base.reshape(3,-1)/1e6;self.d=d.reshape(3,-1,d.shape[-1])/1e6
        self.ref[:,:2]/=1e6;self.n=self.y.shape[1];self.cache=None
        self.w=np.zeros((3,4,self.n));self.w[:,0]=1/self.n;self.w[:,1]=100/self.y/self.n
        for f in range(3):
            for j,t in enumerate([.3,1.]):
                mask=self.y[f]>=t;self.w[f,j+2,mask]=100/self.y[f,mask]/mask.sum()
    def __call__(self,x):
        if self.cache is not None and np.array_equal(x,self.cache[0]):return self.cache[1]
        e=self.base+self.d@x-self.y;sign=np.sign(e);absolute=abs(e)
        vals=np.einsum('fmn,fn->fm',self.w,absolute);g=np.stack([(self.w[f]*sign[f])@self.d[f] for f in range(3)])
        rmse=np.sqrt(np.mean(e*e,1));rg=np.stack([(e[f]@self.d[f])/self.n/rmse[f] for f in range(3)])
        v=np.column_stack([vals[:,0],rmse,vals[:,1:]])/self.ref
        grad=np.concatenate([g[:,:1],rg[:,None],g[:,1:]],1)/self.ref[...,None]
        self.cache=x.copy(),(v,grad);return v,grad

def summarize(predictions,origins):
    data=Data();folds=[]
    for o in origins:
        y=data.values[o:o+289];m=metrics(y,predictions[o]);ref=metrics(y,current(o));r=np.array([m[k]/ref[k] for k in METRICS])
        folds.append(dict(origin=o,metrics=m,reference_metrics=ref,ratios=r.tolist(),mean_gain_percent=float(100*(1-r.mean()))))
    r=np.array([x['ratios'] for x in folds]);avg=r.mean(0)
    out=dict(folds=folds,mean_gain_percent=float(100*(1-r.mean())),metric_gain_percent=dict(zip(METRICS,(100*(1-avg)).tolist())),
             metric_wins=int((avg<1-1e-8).sum()),improved_origins=int((r.mean(1)<1).sum()),
             weakest_gain_percent=float(100*(1-avg.max())),worst_deterioration_percent=float(max(0,100*(r.max()-1))))
    out['eligible']=out['mean_gain_percent']>1e-6 and out['improved_origins']>len(origins)/2 and out['worst_deterioration_percent']<=2+1e-7
    out['five']=out['eligible'] and out['metric_wins']==5;out['four']=out['eligible'] and out['metric_wins']>=4
    out['target_one_percent']=out['five'] and out['mean_gain_percent']>=1
    return out

def fit_meta(cfg,obj):
    designs=[design(o,cfg) for o in DEV];base=np.stack([x[0] for x in designs]);d=np.stack([x[1] for x in designs])
    y=np.stack([Data().values[o:o+289] for o in DEV]);score=Scores(y,base,d);n=d.shape[-1]
    bounds=[(-.01,.01)] if cfg is None else [(0,.5),(-.01,.01)]
    def fun(x):
        v,g=score(x[:n]);pen=.001*np.mean(x[:n]**2);pg=.002*x[:n]/n
        if obj=='mean':return v.mean()+pen,g.mean((0,1))+pg
        return -x[-1]+pen,np.r_[pg,-1.]
    def con(x):
        v,g=score(x[:n]);values=(1.02-v).ravel();jac=-g.reshape(-1,n)
        if obj=='weakest':
            values=np.r_[values,1-v.mean(0)-x[-1]]
            jac=np.vstack([np.column_stack([jac,np.zeros(15)]),np.column_stack([-g.mean(0),-np.ones(5)])])
        return values,jac
    initial=np.zeros(n+(obj=='weakest'))
    if obj=='weakest':bounds=bounds+[(-.1,.1)]
    result=minimize(lambda x:fun(x)[0],initial,jac=lambda x:fun(x)[1],bounds=bounds,
        constraints=[dict(type='ineq',fun=lambda x:con(x)[0],jac=lambda x:con(x)[1])],
        method='SLSQP',options=dict(maxiter=250,ftol=1e-11))
    co=result.x[:n];ps={o:np.maximum(a+dd@co,0) for o,(a,dd) in zip(DEV,designs)}
    for o in DEV:assert np.array_equal(ps[o][288],current(o)[288])
    info=summarize(ps,DEV);name=(cfg['name'] if cfg else 'calibration_control')+'_'+obj
    dest=ROOT/f'runs/development/{name}';dest.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():np.save(dest/f'{o}.npy',p)
    info.update(name=name,config=cfg,objective=obj,coefficients=co.tolist(),optimization_success=bool(result.success),
        optimization_message=str(result.message),minimum_constraint=float(con(result.x)[0].min()),
        predictions={str(o):{'path':(dest/f'{o}.npy').relative_to(PROJECT).as_posix(),'sha256':sha(dest/f'{o}.npy')} for o in DEV})
    write(dest/'result.json',info);return info

def verify():
    guard();data=Data();cfg=dict(block=12,target='arithmetic',ridge=10,name='check');o=720
    original=fit_arrays(data.values,o,cfg);changed=data.values.copy();changed[o:]=1e13
    other=fit_arrays(changed,o,cfg)
    assert all(np.array_equal(original[k],other[k]) for k in original)
    p=coarse_predict(data.values,o,cfg,original);q=coarse_predict(changed,o,cfg,other);assert np.array_equal(p,q)
    mapping=[]
    for o in [720,864,1008,1439,1728]:
        for b in [6,12,24]:
            for target in ['arithmetic','geometric']:
                cfg=dict(block=b,target=target);x,anchor=feature_anchor(data.values[:o],o,b,target)
                raw=np.ascontiguousarray(data.values[o-288:o]).reshape(288//b,b,217)
                expected=np.log1p(raw.mean(1)) if target=='arithmetic' else np.log1p(raw).mean(1)
                assert np.array_equal(anchor.T,expected)
                mapping.append(dict(origin=o,block=b,target=target,last_visible_index=o-1,
                    future_blocks_partition_first288=True,step289='current unchanged'))
    designs=[design(o,None) for o in DEV];base=np.stack([a for a,d in designs]);d=np.stack([d for a,d in designs]);y=np.stack([data.values[o:o+289] for o in DEV]);score=Scores(y,base,d)
    x=np.array([.0004321]);v,g=score(x);step=1e-7
    finite=(score(x+step)[0]-score(x-step)[0])/(2*step)
    assert np.max(abs(g[...,0]-finite))<.001
    write(ROOT/'runs/verification.json',dict(source_sha256=sha(__file__),prefix_model_exact=True,prefix_predictions_exact=True,
        all_training_targets_before_cutoff=True,origin_mappings=mapping,score_gradient_max_error=float(np.max(abs(g[...,0]-finite))),
        CONF_predictions_read=False,GPU_used=False))

def search():
    reg=guard();assert (ROOT/'runs/verification.json').exists();assert not (ROOT/'runs/frozen.json').exists()
    for o in DEV:assert sha(CURRENT/f'{o}.npy')==reg['baseline_hashes'][str(o)]
    rows=[]
    for cfg in [None]+configs():
        if cfg:
            for o in DEV:train(cfg,o)
        for obj in ['mean','weakest']:
            name=(cfg['name'] if cfg else 'calibration_control')+'_'+obj
            path=ROOT/f'runs/development/{name}/result.json'
            row=read(path) if path.exists() else fit_meta(cfg,obj);rows.append(row)
            write(ROOT/'runs/screen.json',rows)
            print('DEV',name,round(row['mean_gain_percent'],6),row['metric_wins'],row['improved_origins'],flush=True)

def freeze():
    reg=guard();assert not (ROOT/'runs/frozen.json').exists();rows=read(ROOT/'runs/screen.json');assert len(rows)==26
    pool=[r for r in rows if r['five']];tier='five'
    if not pool:pool=[r for r in rows if r['four']];tier='four_fallback'
    selected=[]
    if pool:
        selected=[max(pool,key=lambda r:(round(r['mean_gain_percent'],7),r['weakest_gain_percent']))]
        remaining=[r for r in pool if r['predictions']!=selected[0]['predictions'] and r['name']!=selected[0]['name']]
        if remaining:
            second=max(remaining,key=lambda r:(round(r['weakest_gain_percent'],7),r['mean_gain_percent']))
            if any(not np.array_equal(np.load(PROJECT/selected[0]['predictions'][str(o)]['path']),np.load(PROJECT/second['predictions'][str(o)]['path'])) for o in DEV):selected.append(second)
    out=dict(created_unix=time.time(),protocol_sha256=sha(ROOT/'coarse_protocol.json'),source_sha256=sha(__file__),
        screen_sha256=sha(ROOT/'runs/screen.json'),selected=selected,tier=tier if selected else 'none',
        historical_not_blind=True,CONF_not_read=True,baseline=reg['baseline'],
        target_achieved_on_DEV=any(r['target_one_percent'] for r in selected))
    write(ROOT/'runs/frozen.json',out)
    print('FROZEN',[(r['name'],r['mean_gain_percent']) for r in selected],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','verify','search','freeze']);a=p.parse_args();globals()[a.command]()
