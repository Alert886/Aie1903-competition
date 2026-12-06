"""Rebuild missing formal point parents without reading the sealed Sunday rows."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
import sys,ast,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize
HERE=Path(__file__).resolve().parent;ROAD=HERE.parent
sys.path.insert(0,str(ROAD/'batch01'));import replay_r81 as replay
from common import ROOT,read,write,prediction
from preflight import functions
SCRIPTS=ROOT/'track_cell30/scripts';H=289
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
SOURCE_FILES=['round33_protocol.py','round36_robust.py','round30_decisions.py','round41_fit.py','round48_fit.py','round50_state_trees.py','round52_five_metric_bayes.py',
    'round55_mae_rmse_regime_quantile.py','round56_fourier_regime_hybrid.py','round57_dual_regime_fourier_integral.py','round58_consensus_tail_booster.py','round59_pareto_bridge_and_bound.py','round60_gpu_representations.py','round61_cell_scale_calibrated_gpu_pareto.py','round81_cell30_eight_phase.py']
BASE={'np':np,'pd':pd,'lgb':lgb,'H':289,'CELLS':30,'minimize':minimize}
functions(SCRIPTS/'round33_protocol.py',['metrics'],BASE)
functions(SCRIPTS/'round41_fit.py',['at_quantile','integral'],BASE)
functions(SCRIPTS/'round56_fourier_regime_hybrid.py',['clock_basis'],BASE)
metrics=BASE['metrics'];at_quantile=BASE['at_quantile'];integral=BASE['integral'];clock_basis=BASE['clock_basis']
def expected(o):
    if o==1728:return read(ROOT/replay.R48/'gpu/foundation/chronos/raw/1728/complete.json')['input_sha256']
    return next(x['sha256'] for x in read(ROOT/replay.R48/'plan.json')['origins'] if x['origin']==o)
def load_quantiles(model,transform,o,digest):return replay.quantile(replay.R48,model,transform,o,digest)
def safe_history(prefix,o,base):
    x=np.asarray(prefix[:o],float);valid=np.isfinite(x).all(1);clocks=np.arange(o)%288
    rows=[];last=x[max(0,o-288):];last=last[np.isfinite(last).all(1)];short=x[max(0,o-12):];short=short[np.isfinite(short).all(1)]
    assert len(last)>0 and len(short)>0
    momentum=np.clip(np.log((short.mean(0)+1)/(last.mean(0)+1))/np.log(3),-1,1)
    net=np.clip(np.log((short.mean()+1)/(last.mean()+1))/np.log(3),-1,1)
    frequency=(last>2*np.maximum(np.median(last,axis=0),1)).mean(0)
    for h in range(H):
        clock=(o+h)%288;distance=(clocks-clock+144)%288-144;local=x[(abs(distance)<=6)&valid]
        if not len(local):rows.append(np.full((30,8),np.nan));continue
        m=np.median(local,0);lo,hi=np.quantile(local,[.25,.75],axis=0);decay=np.exp(-h/72)
        rows.append(np.stack([np.clip(np.log((m+1)/(base[h]+1))/np.log(3),-1,1),
            np.clip((hi-lo)/np.maximum(m,1),0,2)/2,(local>2*np.maximum(m,1)).mean(0),
            momentum*decay,frequency,np.full(30,net*decay),np.full(30,min(len(local)/65,1)),np.full(30,h/288)],-1))
    return np.stack(rows)
def safe_features(prefix,o,b,experts):
    observed=prefix[:o][np.isfinite(prefix[:o]).all(1)];assert len(observed)>0
    scale=np.maximum(np.median(observed,0),1);lower,upper=np.quantile(observed,[.1,.9],axis=0)
    profiles=np.stack([np.log1p(scale/1e6),np.clip((upper-lower)/scale,0,10)/10,
        np.clip(observed.std(0)/scale,0,5)/5,(observed<=3e5).mean(0)],-1)
    phase=(o+np.arange(H)-2)*2*np.pi/288
    return np.concatenate([np.log1p(b/1e6)[...,None],np.clip((experts-b[...,None])/np.maximum(b[...,None],3e5),-2,2),
        safe_history(prefix,o,b),np.broadcast_to(profiles,(H,30,4)),np.broadcast_to(np.stack([np.sin(phase),np.cos(phase)],-1)[:,None],(H,30,2))],-1)
def safe_scales(prefix,o):
    x=prefix[:o];keep=np.isfinite(x[288:]).all(1)&np.isfinite(x[:-288]).all(1)
    assert keep.any();v=metrics(x[288:][keep],x[:-288][keep]);obs=x[np.isfinite(x).all(1)]
    return dict(s_mae=max(float(v[0]),1),s_rmse=max(float(v[1]),1),s_mape=max(float(v[2])/100,1e-6),
        s_m30=max(float(v[3])/100,1e-6),s_m100=max(float(v[4])/100,1e-6),p30=max(float((obs>=3e5).mean()),.05),p100=max(float((obs>=1e6).mean()),.05))
def safe_fourier(prefix,o):
    idx=np.flatnonzero(np.isfinite(prefix[:o]).all(1));idx=idx[idx>=290];obs=prefix[idx];assert len(idx)>0
    x=clock_basis(idx,6);q=clock_basis(np.arange(o,o+H),6);reg=np.diag([0.]+[.01]*12)
    gram=x.T@x/len(idx)+reg;cap=3*obs.max(0)
    coef=np.linalg.solve(gram,x.T@np.log1p(obs)/len(idx));p=np.expm1(np.clip(q@coef,0,np.log1p(cap)))
    sc=np.maximum(obs.mean(0),1);coef=np.linalg.solve(gram,x.T@np.arcsinh(obs/sc)/len(idx))
    a=np.clip(np.maximum(np.sinh(q@coef)*sc,0),0,cap)
    return p,a,290
def safe_anchor(prefix,o):
    idx=np.flatnonzero(np.isfinite(prefix[:o]).all(1));idx=idx[idx>=290];obs=prefix[idx];clock=idx%288
    groups=[obs[clock==(o+h)%288] for h in range(H)];assert all(len(x)>0 for x in groups)
    return .5*np.stack([x.mean(0) for x in groups]).mean(0)+.5*np.stack([np.median(x,axis=0) for x in groups]).mean(0),290
def generic():return {**BASE,'load_quantiles':load_quantiles,'load_gpu_variant':lambda m,t,o,s:replay.quantile(replay.R60,m,t,o,s),'causal_weekday_fourier':safe_fourier}
def build_parents(y):
    orig=(336,625,861,1150,1439,1728);mature=(336,625,1150,1439);plan=read(ROOT/replay.R48/'plan.json')
    gate=generic();gate.update(CAP=.20,REG=.003);functions(SCRIPTS/'round36_robust.py',['basis','risks','fit'],gate)
    dec=generic();functions(SCRIPTS/'round30_decisions.py',['decision'],dec)
    pools={};r30={};reference={};design={};receipt={'gates':[],'trees':[]};trace={}
    for o in orig:
        digest=expected(o);experts={};qs={}
        for model in plan['foundations']:
            for transform in plan['transforms']:
                q,l=load_quantiles(model,transform,o,digest);qs[(model,transform)]=(q,l)
                experts[f'{model}_{transform}_median']=at_quantile(q,l,.5)
                if model in ('timestral','t0gamma') and transform=='raw':experts[f'{model}_raw_integral']=integral(q,l)
        for family in ('simple','legacy_multiscale'):
            parts=[]
            for seed in plan['neural_seeds']:
                folder=ROOT/replay.R48/f'gpu/neural/{family}/s{seed}/{o}';meta=read(folder/'complete.json')
                assert meta['input_sha256']==digest and meta['max_label']<o
                parts.append(np.load(folder/'prediction.npy',allow_pickle=False))
            experts[f'lstm_{family}']=np.mean(parts,axis=0)
        idx=np.arange(o);valid=np.isfinite(y[:o]).all(1);clock=[]
        for h in range(H):
            samples=y[:o][valid&(idx%288==(o+h)%288)]
            clock.append(samples.mean(0) if len(samples) else np.full(30,np.nan))
        experts['clock_mean']=np.stack(clock);pools[o]=np.stack([experts[n] for n in plan['expert_pool']],-1)
        reference[o]=prediction(replay.R48,o,'R45_style_causal_rebuild') if o!=1728 else None
        if o==336:r30[o]=reference[o].copy()
        else:
            prior=list(mature) if o==1728 else [s for s in orig if s+H<=o and s in (336,625,1150)]
            err=[]
            for s in prior:
                cq,cl=load_quantiles('chronos','raw',s,expected(s));tq,tl=load_quantiles('timesfm','raw',s,expected(s))
                dual=.5*(at_quantile(cq,cl,.45)+at_quantile(tq,tl,.45));truth=y[s:s+H];assert np.isfinite(truth).all();err.append(dual-truth)
            e=np.concatenate(err);sc=np.maximum([abs(e).mean(),np.sqrt((e*e).mean())],1)
            cq,cl=qs['chronos','raw'];tq,tl=qs['timesfm','raw'];lq,ll=qs['timesfm','log']
            r30[o]=.75*(.5*(at_quantile(cq,cl,.45)+at_quantile(tq,tl,.45)))+.25*dec['decision'](lq,sc,.25)
        design[o]=gate['basis'](r30[o],pools[o],'flow_worst_day')
        if o!=1728:trace[f'{o}_gate_design']=design[o]
    p=r30[1728].copy();dim=design[1728].shape[-1];assert np.isfinite(design[1728]).all()
    for group in range(5):
        dest=np.arange(30)%5==group;tr=~dest;blocks=[];counts={}
        for s in mature:
            yy=y[s:s+H,tr].ravel()/1e6;b=r30[s][:,tr].ravel()/1e6;d=design[s][:,tr].reshape(-1,dim)
            keep=np.isfinite(yy)&np.isfinite(b)&np.isfinite(d).all(1);counts[str(s)]=int(keep.sum())
            if keep.any():blocks.append((yy[keep],b[keep],d[keep]))
        assert blocks;model=gate['fit'](blocks,'flow_worst_day',pools[1728].shape[-1]);receipt['gates'].append({'group':group,'valid_rows':counts,**model})
        p[:,dest]+=1e6*(design[1728][:,dest]@np.asarray(model['weights']))
        print('FORMAL_SAFE_GATE',group,model['accepted'],counts,flush=True)
    assert np.isfinite(p).all() and (p>=0).all();reference[1728]=p
    train=generic();functions(SCRIPTS/'round50_state_trees.py',['train_model'],train);xs={s:safe_features(y[:s],s,reference[s],pools[s]) for s in (*mature,1728)}
    assert np.isfinite(xs[1728]).all();r50={};treeplan=read(ROOT/'round50_cell30_state_trees_20261104/plan.json')
    folder=HERE/'legacy_models';folder.mkdir(exist_ok=True)
    for kind in ('joint','mean','median'):
        out=p.copy()
        for group in range(5):
            dest=np.arange(30)%5==group;tr=~dest;x=np.concatenate([xs[s][:,tr] for s in mature]);truth=np.concatenate([y[s:s+H,tr] for s in mature]);base=np.concatenate([reference[s][:,tr] for s in mature])
            flat=x.reshape(-1,x.shape[-1]);yy=truth.ravel();bb=base.ravel();keep=np.isfinite(flat).all(1)&np.isfinite(yy)&np.isfinite(bb)
            model=train['train_model'](flat[keep],yy[keep],bb[keep],kind,treeplan)
            query=xs[1728][:,dest].reshape(-1,x.shape[-1]);raw=model.predict(query,num_threads=4)
            modelpath=folder/f'{kind}_group{group}.txt';modelpath.write_text(model.model_to_string(),encoding='utf-8')
            restored=lgb.Booster(model_str=modelpath.read_text(encoding='utf-8'));np.testing.assert_array_equal(raw,restored.predict(query,num_threads=4))
            out[:,dest]+=np.clip(.25*raw.reshape(H,dest.sum())*1e6,-.15*p[:,dest],.15*p[:,dest])
            receipt['trees'].append({'kind':kind,'group':group,'valid_training_points':int(keep.sum()),'dropped_unavailable_points':int((~keep).sum()),'model_sha256':sha(modelpath),'reload_bitwise':True})
        r50[kind]=out;print('FORMAL_SAFE_TREE',kind,flush=True)
    for s in xs:trace[f'{s}_tree_features']=xs[s]
    trace['1728_gate_design']=design[1728];np.savez_compressed(HERE/'legacy_feature_evidence.npz',**trace)
    bayes=generic();bayes.update(LEVELS=np.arange(1,10)/10,CAND_TAUS=np.linspace(.1,.9,81),SCENARIO_WEIGHTS={('timesfm','raw'):.4,('timesfm','log'):.3,('t0gamma','log'):.3})
    functions(SCRIPTS/'round52_five_metric_bayes.py',['five_metric_bayes_decision','load_composite_deciles'],bayes)
    scales=safe_scales(y,1728);deciles=bayes['load_composite_deciles'](1728,expected(1728));b,_=bayes['five_metric_bayes_decision'](deciles,scales,2.)
    d50=dec['decision'](deciles,np.array([scales['s_mae'],scales['s_rmse']]),.5)
    low=.7*b+.3*r50['joint'];high=np.clip((p-8e5)/(p+1e6),0,1);r54=low+.35*high*(d50-low)
    f55=generic();f55.update(LEVELS=np.arange(1,10)/10,DEC_WEIGHTS={('timesfm','raw'):.5,('timesfm','log'):.2,('t0gamma','log'):.15,('timestral','log'):.15})
    functions(SCRIPTS/'round55_mae_rmse_regime_quantile.py',['load_four_model_deciles','eval_tau_schedule','build_candidates_for_origin'],f55)
    c55,_=f55['build_candidates_for_origin'](1728,expected(1728),p,r50['joint'],r50['mean'])
    c={}
    for number,file,args in [(56,'round56_fourier_regime_hybrid.py',(y,1728,r54,c55['adaptive_tree_hybrid'],c55['adaptive_strong_tail'])),
        (57,'round57_dual_regime_fourier_integral.py',(y,1728,expected(1728),p,r54,r50['joint'],r50['mean'])),
        (58,'round58_consensus_tail_booster.py',(y,1728,expected(1728),p,r50['joint'],r50['median'],r50['mean']))]:
        ns=generic();functions(SCRIPTS/file,['build_candidates_for_origin'],ns);c[number]=ns['build_candidates_for_origin'](*args)[0]
    n59=generic();functions(SCRIPTS/'round59_pareto_bridge_and_bound.py',['build_candidates_for_origin'],n59)
    c59=n59['build_candidates_for_origin'](r54,c[56]['fourier_r54_bridge'],c[57]['dual_regime_600k'],c[58]['consensus_trim7_tail45'])
    n60=generic();functions(SCRIPTS/'round60_gpu_representations.py',['build_candidates_for_origin'],n60)
    c60=n60['build_candidates_for_origin'](1728,expected(1728),p,c59['pareto_bridge_50_50'],c59['pareto_tri_40_30_30'])
    n61=generic();n61['cell_weekday_anchor']=safe_anchor;functions(SCRIPTS/'round61_cell_scale_calibrated_gpu_pareto.py',['calibrate_branch','build_candidates_for_origin'],n61)
    c61,_,_=n61['build_candidates_for_origin'](y,1728,p,c[56]['fourier_r54_bridge'],c59['pareto_bridge_50_50'],c60['gpu_gated_pareto'])
    arrays={'ref':p,'r56':c[56]['fourier_r54_bridge'],'r60':c60['gpu_gated_pareto'],'r61':c61['cal_gpu_pareto_25'],'r54':r54,**{f'r50_{k}':v for k,v in r50.items()}}
    assert all(v.shape==(H,30) and np.isfinite(v).all() and (v>=0).all() for v in arrays.values())
    np.savez_compressed(HERE/'weekday_upstream.npz',**arrays);receipt.update({'scales':scales,'formal_query_features_finite':True,'original_sunday_observations_loaded':0,'source_hashes':{f:sha(SCRIPTS/f) for f in SOURCE_FILES}})
    write(HERE/'weekday_upstream_receipt.json',receipt);return arrays
def csv_asset(path,manifest):
    entry=next(x for x in read(manifest)['exports'] if x['file']==path.name);assert sha(path)==entry['sha256']
    return pd.read_csv(path,index_col=0,float_precision='round_trip').to_numpy(float)
def main():
    if (HERE/'legacy_directions.npz').exists():raise FileExistsError('Formal legacy branch already computed')
    assert (HERE/'DEPLOYMENT_ADAPTATION.json').exists()
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0,nrows=1438)
    assert frame.shape==(1438,30) and (pd.to_datetime(frame.index).dayofweek<5).all()
    y=np.full((1728,30),np.nan);y[290:]=frame.to_numpy(float);up=build_parents(y)
    r78file=ROOT/'round78_cell30_diurnal_four_zone_20261104/submissions/cell30_R78_DIURNAL_FOUR_ZONE_GRAND_PARETO.csv'
    r78=csv_asset(r78file,ROOT/'round78_cell30_diurnal_four_zone_20261104/evaluation.json')
    r65file=ROOT/'cell30_R65_SEVEN_FAMILY_GRAND_PARETO_PURE_CAUSAL.csv';r65=csv_asset(r65file,ROOT/'round65_cell30_seven_family_grand_pareto_20261104/submissions/manifest.json')
    r64file=ROOT/'cell30_R64_TOTO2_FIVE_METRIC_BRIDGE_WEEKEND_ADAPTED.csv';r64adapt=csv_asset(r64file,ROOT/'round65_cell30_seven_family_grand_pareto_20261104/submissions/manifest.json')
    delta=np.load(ROOT/'round45_cell30_consensus_fusion_20261104/predictions/protected_consensus_boost/prediction_1728.npy')-np.load(ROOT/'round36_cell30_robust_20261103/flow_worst_day/prediction_1728.npy')
    assert r64adapt.min()>0;r64=r64adapt-delta;assert (r64>=0).all()
    template=pd.read_csv(ROOT/'track_cell30/rounds/second_guarded_residual_20261111/references/frozen/cell_30_test.csv')
    ns=replay.namespace();original=ns['build_14model_33q_bayes'];args=dict(y_prefix=y,o=1728,sha_o=expected(1728),timestamps=template.iloc[:,0],
        r78=r78,ref=up['ref'],r56=up['r56'],r60=up['r60'],r61=up['r61'],r64_br=r64,r65_g61=r65,emp=replay.empirical_weekday(y[290:],np.arange(290,1728),1728))
    name='c30_r81_eight_phase_ultra_mae_rmse';control=ns['build_r81_for_origin'](**args)[name]
    sys.path.insert(0,str(ROAD/'batch02'));import risk_experiment as risk
    treatments={}
    for mode in ('E08_mask1m','E10_mixture'):
        ns['build_14model_33q_bayes']=risk.factory(ns,original,mode);treatments[mode]=ns['build_r81_for_origin'](**args)[name]
    ns['build_14model_33q_bayes']=original
    sys.path.insert(0,str(ROAD/'batch05'));import train_risk as t
    p=t.load_base(1728);qs=[np.load(t.CACHE/f'origins/1728/{m}_quantiles.npy') for m in t.METHODS]
    p1=np.mean([np.sum(t.MASS*(q>=1e6),axis=0) for q in qs],axis=0);gmask=np.clip((p1-.6)/.3,0,1)
    e08=treatments['E08_mask1m']-control;e10=treatments['E10_mixture']-control
    old81file=ROOT/'track_cell30/submissions/cell30_R81_EIGHT_PHASE_ULTRA_MAE_RMSE.csv';old81=csv_asset(old81file,ROOT/'round81_cell30_eight_phase_harmonic_bayes_20261104/evaluation.json')
    np.savez_compressed(HERE/'legacy_directions.npz',E08=e08,E10=e10,E14=np.maximum(p+gmask*e08,1)-p,
        weekday_clock_empirical=control-old81,corrected_weekday_R81=control,old_formal_R81=old81)
    write(HERE/'LEGACY_IDENTITY.json',{'resolved':True,'identity':'weekday-safe formal deployment adaptation, not exact old-formal replay',
        'new_sunday_access':False,'frozen_assets':{str(f):sha(f) for f in (r78file,r65file,r64file,old81file)},
        'missing_four_rebuilt':['R48','R56','R60','R61'],'correct_original_R60_R61_slots':True,
        'outer_weight_refit':False,'new_internal_gate_fits':5,'new_state_tree_fits':15,
        'legacy_directions_sha256':sha(HERE/'legacy_directions.npz'),'adaptation_plan_sha256':sha(HERE/'DEPLOYMENT_ADAPTATION.json')})
    print('Built all formal legacy directions under sealedSunday adaptation; no official test labels or outerweight fit.',flush=True)
if __name__=='__main__':main()
