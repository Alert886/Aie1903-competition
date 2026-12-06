"""Prefix-trained residual distribution forest and predictive five-risk decisions."""
from pathlib import Path
import os,sys,json,time,argparse,importlib.util
os.environ['OPENBLAS_NUM_THREADS']='4';os.environ['OMP_NUM_THREADS']='4';sys.dont_write_bytecode=True
import numpy as np
import lightgbm as lgb
from scipy.optimize import minimize
import coarse_run as c
ROOT=c.ROOT/'conditional';PROJECT=c.PROJECT;DEV=c.DEV
sys.path.insert(0,str(PROJECT/'fusion_next'))
spec=importlib.util.spec_from_file_location('innovation_old_tree_features',PROJECT/'fusion_next/trees.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
PAST=[288,576,720,864,1008,1152,1439,1728]
EDGES=np.linspace(-4,4,257);BINS=len(EDGES)+1

def configs():return [dict(leaf=l,depth=d,name=f'leaf{l}_depth{d}') for l in [512,2048] for d in [8,16]]
def hashes():
    paths=[Path(__file__),Path(c.__file__),PROJECT/'fusion_next/trees.py',PROJECT/'fusion_next/support.py',PROJECT/'fusion_frontier/common.py',PROJECT/'fusion_frontier/cpu_models.py']
    return {p.relative_to(PROJECT).as_posix():c.sha(p) for p in paths}
def register():
    assert not (ROOT/'protocol.json').exists();delivery=c.read(PROJECT/'accuracy_seed_next/delivery_selection.json')
    item=next(x for x in delivery['candidates'] if x['name']=='objective_equal_average')
    c.write(ROOT/'protocol.json',dict(created_unix=time.time(),source_sha256=hashes(),data=c.Data().fingerprint,
        current_reference=c.CURRENT.relative_to(PROJECT).as_posix(),baseline_hashes={k:v['sha256'] for k,v in item['predictions'].items()},
        development=DEV,confirmation=c.CONF,configs=configs(),forest_count=4,expert_outputs=8,meta_fits=18,
        forest='LightGBM random forest200trees,63leaves max, depth8/16,min_leaf512/2048,bagging0.8,feature_fraction0.8,seed42,4CPUthreads; log1p residual target, no metric tilt during distribution estimation.',
        training='Each past rawC/T forecast origin strictly before cutoff; include labels only at target timestamp<cutoff. Recompute35historical features at each own origin. Inverse multiplicity weights by absolute label timestamp. Leaf distributions use all valid weighted training rows reaching that leaf, not only bootstrap rows; no out-of-bag validity claims.',
        conditional_distribution='258fixed residual bins:257edges uniformly from-4to4 plus two unbounded tails. Retain leaf probability, first and second exp(residual) moments. Average leaf distributions over trees. Each nonempty bin support is its probability-weighted mean ratio; tails retained, not clipped. Approximate absolute/threshold risks by support values; preserve first/second moments for predictiveRMSE.',
        future_events='M3/M6 masks are indicators of predicted distribution supportY>=300000/1000000, never actual futureY. Event denominators are expected future frequencies under the same predicted distribution. Training-only rawC/T five metrics provide normalization. Expected metric ratios are an internal surrogate, not the official score or exact expected random-ratio score.',
        decision='Outputs matched conditional median and joint predictive five-risk minimizer. Risk includes expected weighted absolute error plus sqrt(global predicted expected squared error). Iterate majorization with fixedRMSE coefficient at most20steps. No labels used by this function. Refit neither forest nor decision using future values.',
        integration='Each output clipped relative tocurrent within1/1.5..1.5 inlog1p. Fixed2parameters: expert strength[0,.5] and calibration[-.01,.01]. Mean/weakest DEV objectives,15individual2percent guards, matched2calibration-onlycontrols. At most2frozen using same5then4priority and actual majority/overall criteria.',
        seed=42,historical_not_blind=True,independent_validation=False,no_automatic_submission=True,GPU_used=False,
        external_anchor_interface='The distribution decoder takes raw_anchor[289,217] plus conditional ratio moments. Current training/query anchor is immutable rawC/T. Any newTiRex anchor requires separately registered matched prefix forecasts and training calibration, not a silent query replacement.',
        sources=['https://www.jmlr.org/beta/papers/v7/meinshausen06a.html','https://github.com/zillow/quantile-forest','https://lightgbm.readthedocs.io/en/latest/Parameters.html']))
    c.write(ROOT/'environment.json',dict(python=sys.version,numpy=np.__version__,lightgbm=lgb.__version__,scipy=__import__('scipy').__version__))
def guard():
    p=c.read(ROOT/'protocol.json');assert p['source_sha256']==hashes();assert p['data']==c.Data().fingerprint
    return p

def bank(values,o):
    history=np.ascontiguousarray(values[:o]);xs=[];ys=[];ps=[];times=[];source=[]
    for s in PAST:
        if s>=o:break
        n=min(289,o-s);x=old.extra(history[:s],s)[:n];raw=old.raw(s)[:n]
        xs.append(x);ys.append(history[s:s+n]);ps.append(raw);times.extend(range(s,s+n));source.extend([s]*n)
    times=np.array(times);assert len(times) and times.max()<o
    weight=1/np.bincount(times,minlength=o)[times]
    shape=(len(times),217)
    return np.concatenate(xs).reshape(-1,x.shape[-1]),np.concatenate(ys).ravel(),np.concatenate(ps).ravel(),np.broadcast_to(weight[:,None],shape).ravel(),times,np.array(source)

def normalizers(y,p,w):
    ae=abs(y-p);sw=w.sum();out=dict(MAE=float(np.sum(w*ae)/sw),RMSE=float(np.sqrt(np.sum(w*ae**2)/sw)),MAPE=float(100*np.sum(w*ae/y)/sw))
    for k,t in [('M3',3e5),('M6',1e6)]:
        mask=y>=t;assert w[mask].sum()>0;out[k]=float(100*np.sum(w[mask]*ae[mask]/y[mask])/w[mask].sum())
    return out

def build_leaf_statistics(model,x,y,p,w):
    leaf=model.predict(x,pred_leaf=True);residual=np.log1p(y)-np.log1p(p);rho=np.exp(residual)
    bins=np.searchsorted(EDGES,residual,side='right');L=int(leaf.max())+1
    stats=np.zeros((leaf.shape[1],3,L,BINS),dtype=np.float64)
    for tree in range(leaf.shape[1]):
        index=leaf[:,tree]*BINS+bins
        for moment,weight in enumerate([w,w*rho,w*rho*rho]):
            stats[tree,moment]=np.bincount(index,weights=weight,minlength=L*BINS).reshape(L,BINS)
        totals=stats[tree,0].sum(1);assert np.all(totals[np.unique(leaf[:,tree])]>0)
        stats[tree]/=np.maximum(totals[:,None],1e-100)[None]
    return stats

def distribution(model,stats,x):
    leaf=model.predict(x,pred_leaf=True);n=len(x);out=np.zeros((3,n,BINS),dtype=np.float64)
    for start in range(0,n,1024):
        end=min(n,start+1024)
        for t in range(leaf.shape[1]):
            out[:,start:end]+=stats[t,:,leaf[start:end,t],:].transpose(1,0,2)
    out/=leaf.shape[1];np.testing.assert_allclose(out[0].sum(1),1,rtol=1e-12,atol=1e-12)
    return out

def decode(raw,moments,norm):
    """No labels argument: all threshold events come from distribution support."""
    shape=raw.shape;p=raw.ravel();prob=moments[0]
    centers=np.r_[EDGES[0]-.5*(EDGES[1]-EDGES[0]),.5*(EDGES[:-1]+EDGES[1:]),EDGES[-1]+.5*(EDGES[1]-EDGES[0])]
    rho=np.divide(moments[1],prob,out=np.broadcast_to(np.exp(centers),prob.shape).copy(),where=prob>0)
    rho2=np.divide(moments[2],prob,out=rho*rho,where=prob>0)
    y=np.maximum((p[:,None]+1)*rho-1,1.)
    mu=np.sum(prob*y,1)
    variance=np.sum(prob*((y-mu[:,None])**2+(p[:,None]+1)**2*np.maximum(rho2-rho*rho,0)),1)
    cumulative=np.cumsum(prob,1);median=y[np.arange(len(p)),np.argmax(cumulative>=.5,axis=1)]
    pi3=float(np.mean(np.sum(prob*(y>=3e5),1)));pi6=float(np.mean(np.sum(prob*(y>=1e6),1)))
    factor=1/norm['MAE']+100/(y*norm['MAPE'])
    factor+=100*(y>=3e5)/(y*max(pi3,1e-8)*norm['M3'])
    factor+=100*(y>=1e6)/(y*max(pi6,1e-8)*norm['M6'])
    weight=prob*factor;cw=np.cumsum(weight,1);total=cw[:,-1];cw_before=cw-weight
    def risk(a):return float(np.mean(np.sum(weight*abs(a[:,None]-y),1))+np.sqrt(np.mean((a-mu)**2+variance))/norm['RMSE'])
    a=median.copy();initial=risk(a);trace=[initial]
    for iteration in range(20):
        coefficient=1/(norm['RMSE']*max(np.sqrt(np.mean((a-mu)**2+variance)),1e-20))
        after=2*cw-total[:,None]+coefficient*(y-mu[:,None])
        index=np.argmax(after>=0,axis=1);ii=np.arange(len(p));upper=y[ii,index]
        lower=y[ii,np.maximum(index-1,0)]
        root=mu+(total-2*cw_before[ii,index])/coefficient
        proposal=np.minimum(upper,np.maximum(lower,root));newrisk=risk(proposal)
        assert newrisk<=trace[-1]+1e-8
        trace.append(newrisk);difference=np.max(abs(proposal-a)/np.maximum(a,1));a=proposal
        if difference<1e-7:break
    assert np.isfinite(a).all() and (a>=0).all()
    return {'median':median.reshape(shape),'five_risk':a.reshape(shape)},dict(predicted_M3_event_probability=pi3,predicted_M6_event_probability=pi6,
        initial_predictive_risk=initial,final_predictive_risk=trace[-1],iterations=iteration+1,risk_trace=trace,
        decision_uses_actual_future_labels=False,distribution_bins=BINS,mean_conditional_variance=float(variance.mean()))

def folder(cfg,o):return ROOT/f"runs/forests/{cfg['name']}/{o}"
def train(cfg,o):
    guard();out=folder(cfg,o)
    if (out/'complete.json').exists():return
    start=time.perf_counter();data=c.Data();x,y,p,w,times,source=bank(data.values,o)
    target=np.log1p(y)-np.log1p(p)
    params=dict(boosting_type='rf',objective='regression',num_boost_round=200,num_leaves=63,
        max_depth=cfg['depth'],min_data_in_leaf=cfg['leaf'],max_bin=127,feature_fraction=.8,bagging_fraction=.8,
        bagging_freq=1,seed=42,bagging_seed=42,feature_fraction_seed=42,data_random_seed=42,
        num_threads=4,force_col_wise=True,deterministic=True,verbosity=-1)
    model=lgb.train(params,lgb.Dataset(x,label=target,weight=w,categorical_feature=[12]),num_boost_round=200)
    stats=build_leaf_statistics(model,x,y,p,w);norm=normalizers(y,p,w)
    query=old.extra(np.ascontiguousarray(data.values[:o]),o).reshape(-1,x.shape[-1])
    moment=distribution(model,stats,query);predictions,diagnostic=decode(old.raw(o),moment,norm)
    out.mkdir(parents=True,exist_ok=True);(out/'model.txt').write_text(model.model_to_string(),encoding='utf-8');np.savez_compressed(out/'leaf_stats.npz',statistics=stats)
    for name,pred in predictions.items():np.save(out/f'{name}.npy',pred)
    info=dict(config=cfg,origin=o,seconds=time.perf_counter()-start,source_sha256=hashes(),normalizers=norm,
        training_rows=len(y),training_origin_counts={str(s):int((source==s).sum()) for s in np.unique(source)},last_training_label=int(times.max()),
        model_sha256=c.sha(out/'model.txt'),leaf_statistics_sha256=c.sha(out/'leaf_stats.npz'),
        predictions={k:c.sha(out/f'{k}.npy') for k in predictions},decision=diagnostic)
    c.write(out/'complete.json',info);print('DISTRIBUTION_TRAIN',cfg['name'],o,round(time.perf_counter()-start,2),flush=True)

def design(o,cfg,decision):
    base=c.current(o)
    if cfg is None:return base,base[...,None]
    prediction=np.load(folder(cfg,o)/f'{decision}.npy',allow_pickle=False)
    delta=np.expm1(np.log1p(base)+np.clip(np.log1p(prediction)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
    return base,np.stack([delta,base],-1)

def meta(cfg,decision,obj):
    designs=[design(o,cfg,decision) for o in DEV];base=np.stack([x[0] for x in designs]);d=np.stack([x[1] for x in designs]);n=d.shape[-1]
    y=np.stack([c.Data().values[o:o+289] for o in DEV]);score=c.Scores(y,base,d)
    bounds=[(-.01,.01)] if cfg is None else [(0,.5),(-.01,.01)]
    def fun(x):
        v,g=score(x[:n]);pen=.001*np.mean(x[:n]**2);pg=.002*x[:n]/n
        return (v.mean()+pen,g.mean((0,1))+pg) if obj=='mean' else (-x[-1]+pen,np.r_[pg,-1.])
    def con(x):
        v,g=score(x[:n]);vv=(1.02-v).ravel();gg=-g.reshape(-1,n)
        if obj=='weakest':vv=np.r_[vv,1-v.mean(0)-x[-1]];gg=np.vstack([np.column_stack([gg,np.zeros(15)]),np.column_stack([-g.mean(0),-np.ones(5)])])
        return vv,gg
    initial=np.zeros(n+(obj=='weakest'))
    if obj=='weakest':bounds=bounds+[(-.1,.1)]
    fit=minimize(lambda x:fun(x)[0],initial,jac=lambda x:fun(x)[1],bounds=bounds,
        constraints=[dict(type='ineq',fun=lambda x:con(x)[0],jac=lambda x:con(x)[1])],method='SLSQP',options=dict(ftol=1e-11,maxiter=250))
    weights=fit.x[:n];predictions={o:np.maximum(a+dd@weights,0) for o,(a,dd) in zip(DEV,designs)}
    result=c.summarize(predictions,DEV);name=(cfg['name']+'_'+decision if cfg else 'calibration_control')+'_'+obj
    out=ROOT/f'runs/development/{name}';out.mkdir(parents=True,exist_ok=True)
    for o,p in predictions.items():np.save(out/f'{o}.npy',p)
    result.update(name=name,config=cfg,decision=decision,objective=obj,coefficients=weights.tolist(),
        optimization_success=bool(fit.success),optimization_message=str(fit.message),minimum_constraint=float(con(fit.x)[0].min()),
        predictions={str(o):{'path':(out/f'{o}.npy').relative_to(PROJECT).as_posix(),'sha256':c.sha(out/f'{o}.npy')} for o in DEV})
    c.write(out/'result.json',result);return result

def verify():
    guard();data=c.Data();o=720;a=bank(data.values,o);changed=data.values.copy();changed[o:]=1e13;b=bank(changed,o)
    assert all(np.array_equal(x,y) for x,y in zip(a,b));assert a[4].max()<o
    # Synthetic conditional distribution checks require neither real future labels nor a fitted model.
    probs=np.zeros((3,4,BINS));positions=[80,100,150,180]
    for j in range(4):
        for k,mass in zip(positions,[.2,.3,.3,.2]):
            rho=np.exp(.5*(EDGES[k-1]+EDGES[k]));probs[:,j,k]=[mass,mass*rho,mass*rho*rho]
    raw=np.array([[100000.,200000.,500000.,1500000.]])
    norm=dict(MAE=300000.,RMSE=500000.,MAPE=40.,M3=30.,M6=25.)
    pp,diag=decode(raw,probs,norm)
    assert pp['five_risk'].shape==raw.shape and diag['final_predictive_risk']<=diag['initial_predictive_risk']
    c.write(ROOT/'runs/verification.json',dict(source_sha256=hashes(),prefix_training_bank_exact=True,
        last_training_label=int(a[4].max()),synthetic_risk_nonincreasing=True,synthetic_risk=diag,
        future_events_from_distribution_only=True,CONF_predictions_read=False,GPU_used=False))

def search():
    p=guard();assert (ROOT/'runs/verification.json').exists();assert not (ROOT/'runs/frozen.json').exists();rows=[]
    for o in DEV:assert c.sha(c.CURRENT/f'{o}.npy')==p['baseline_hashes'][str(o)]
    for cfg in [None]+configs():
        if cfg:
            for o in DEV:train(cfg,o)
        for decision in (['median','five_risk'] if cfg else ['none']):
            for objective in ['mean','weakest']:
                name=(cfg['name']+'_'+decision if cfg else 'calibration_control')+'_'+objective
                path=ROOT/f'runs/development/{name}/result.json';row=c.read(path) if path.exists() else meta(cfg,decision,objective)
                rows.append(row);c.write(ROOT/'runs/screen.json',rows)
                print('DISTRIBUTION_DEV',name,round(row['mean_gain_percent'],6),row['metric_wins'],flush=True)
def freeze():
    p=guard();assert not (ROOT/'runs/frozen.json').exists();rows=c.read(ROOT/'runs/screen.json');assert len(rows)==18
    pool=[r for r in rows if r['five']];tier='five'
    if not pool:pool=[r for r in rows if r['four']];tier='four_fallback'
    chosen=[]
    if pool:
        chosen=[max(pool,key=lambda r:(round(r['mean_gain_percent'],7),r['weakest_gain_percent']))]
        other=[r for r in pool if r['name']!=chosen[0]['name']]
        if other:
            second=max(other,key=lambda r:(round(r['weakest_gain_percent'],7),r['mean_gain_percent']))
            if any(not np.array_equal(np.load(PROJECT/chosen[0]['predictions'][str(o)]['path']),np.load(PROJECT/second['predictions'][str(o)]['path'])) for o in DEV):chosen.append(second)
    c.write(ROOT/'runs/frozen.json',dict(created_unix=time.time(),source_sha256=hashes(),protocol_sha256=c.sha(ROOT/'protocol.json'),
        screen_sha256=c.sha(ROOT/'runs/screen.json'),selected=chosen,tier=tier if chosen else 'none',CONF_not_read=True,historical_not_blind=True,
        target_achieved_on_DEV=any(r['target_one_percent'] for r in chosen)))
    print('DISTRIBUTION_FROZEN',[(r['name'],r['mean_gain_percent']) for r in chosen],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','verify','search','freeze']);a=p.parse_args();globals()[a.command]()
