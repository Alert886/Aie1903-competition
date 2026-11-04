"""Fit weekday-only controls, then freeze predictions BEFORE Sunday evaluation.

This module never reads Sunday labels or archived fitted prediction caches.
R30/R36/R38 controls reproduce methods, not the full original expert cascade.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np
import pandas as pd
from round33_protocol import ROOT,H,write,read,sha,METRICS,metrics
from round30_decisions import decision
from round36_robust import basis as gate_basis,fit as gate_fit
from round38_calibration import basis as calibration_basis,fit as calibration_fit

OUT=ROOT.parent/'round41_cell30_sunday_holdout_20261103'
ORIGINS=(576,865,1440)
INNER=(576,865)
PRIMARY='R36_style_weekday_refit'


def mature(o):
    return [s for s in INNER if s+H<=min(o,1438)]


def quantiles(model,transform,o):
    folder=OUT/'foundation'/model/transform/str(o)
    meta=read(folder/'complete.json');q=np.load(folder/'quantiles.npy')
    levels=np.array(meta['levels']);assert q.shape==(len(levels),H,30)
    assert meta['weekday_inputs_only'] and meta['origin']==o
    assert np.isfinite(q).all() and (q>=0).all() and (np.diff(q,axis=0)>=0).all()
    return q,levels


def at_quantile(q,levels,level):
    hi=int(np.searchsorted(levels,level));hi=min(max(hi,1),len(levels)-1);lo=hi-1
    weight=(level-levels[lo])/(levels[hi]-levels[lo])
    assert -1e-8<=weight<=1+1e-8
    return q[lo]*(1-weight)+q[hi]*weight


def integral(q,levels):
    x=np.r_[0,levels,1];v=np.concatenate([q[:1],q,q[-1:]])
    return np.sum(.5*(v[1:]+v[:-1])*np.diff(x)[:,None,None],axis=0)


def clock_basis(indices):
    phase=np.asarray(indices)*2*np.pi/288
    return np.column_stack([np.ones(len(phase)),*[f(k*phase) for k in range(1,7) for f in (np.sin,np.cos)]])


def simple_controls(y,inputs,o):
    cutoff=min(o,len(y));clock=np.arange(cutoff)%288;future=np.arange(o,o+H)%288
    mean=np.stack([y[:cutoff][clock==c].mean(0) for c in future])
    lag=inputs[o-288+np.arange(H)%288].copy()
    x=clock_basis(np.arange(cutoff));xf=clock_basis(np.arange(o,o+H))
    coef=np.linalg.solve(x.T@x/cutoff+np.diag([0.]+[.01]*12),x.T@np.log1p(y[:cutoff])/cutoff)
    fourier=np.expm1(np.clip(xf@coef,0,np.log1p(3*y[:cutoff].max(0))))
    return {'weekday_clock_mean':mean,'weekday_last_day':lag,'weekday_fourier':fourier}


def build_pool(y,inputs):
    pool={};fidelity={}
    def add(name,o,p,kind,description):
        assert p.shape==(H,30) and np.isfinite(p).all() and (p>=0).all()
        pool.setdefault(name,{})[o]=p
        fidelity[name]=dict(kind=kind,description=description)
    for o in ORIGINS:
        for name,p in simple_controls(y,inputs,o).items():add(name,o,p,'weekday_control','Uses weekday training data only.')
        for family in ('simple','legacy_multiscale'):
            members=[]
            for seed in (42,1903):
                folder=OUT/'neural'/family/f's{seed}'/str(o);m=read(folder/'complete.json')
                assert m['weekday_labels_only'] and m['reload_equal']
                assert m['last_training_label']<m['train_cutoff']<=min(o,1438)
                members.append(np.load(folder/'prediction.npy'))
            add('lstm_'+family,o,np.mean(members,axis=0),'fresh_weekday_training','Two fixed seeds; archived architecture; no old fitted weights.')
        for model in ('chronos','timesfm','timestral','t0gamma'):
            for transform in ('raw','log'):
                q,levels=quantiles(model,transform,o)
                add(f'{model}_{transform}_median',o,at_quantile(q,levels,.5),'fresh_expert_inference','Pinned pretrained model with weekday context only.')
                if model in ('timestral','t0gamma') and transform=='raw':
                    add(f'{model}_{transform}_integral',o,integral(q,levels),'fresh_expert_inference','Piecewise-linear quantile integral; constant tails.')
        cq,cl=quantiles('chronos','raw',o);tq,tl=quantiles('timesfm','raw',o)
        c45=at_quantile(cq,cl,.45);t45=at_quantile(tq,tl,.45)
        add('early_dual_foundation',o,.5*(c45+t45),'archived_core_recipe',
            'Original Chronos2/TimesFM3 raw q40/q50 midpoint blend; not full early final_fusion.')
    return pool,fidelity


def fit_gate(y,base,experts):
    result={};records={};k=experts[576].shape[-1]
    designs={o:gate_basis(base[o],experts[o],'flow_worst_day') for o in ORIGINS}
    for o in ORIGINS:
        prior=mature(o);p=base[o].copy();groups=[]
        for group in range(5) if prior else []:
            val=np.arange(30)%5==group;tr=~val;dim=designs[o].shape[-1]
            blocks=[(y[s:s+H,tr].ravel()/1e6,base[s][:,tr].ravel()/1e6,designs[s][:,tr].reshape(-1,dim)) for s in prior]
            model=gate_fit(blocks,'flow_worst_day',k)
            p[:,val]+=1e6*(designs[o][:,val]@np.array(model['weights']))
            groups.append(dict(excluded_cells=np.flatnonzero(val).tolist(),model=model))
        assert np.max(abs(p-base[o])/np.maximum(base[o],1e-8))<=.2+1e-7
        result[o]=p;records[o]=dict(training_origins=prior,groups=groups)
        print('GATE_COMPLETE',o,flush=True)
    return result,records


def fit_calibration(y,base,targets):
    result={};records={};designs={o:calibration_basis(base[o]) for o in ORIGINS}
    for o in ORIGINS:
        prior=mature(o);p=base[o].copy();groups=[]
        for group in range(5) if prior else []:
            val=np.arange(30)%5==group;tr=~val
            blocks=[(y[s:s+H,tr].ravel()/1e6,base[s][:,tr].ravel()/1e6,designs[s][:,tr].reshape(-1,5)) for s in prior]
            model=calibration_fit(blocks,targets)
            p[:,val]+=1e6*(designs[o][:,val]@np.array(model['weights']))
            groups.append(dict(excluded_cells=np.flatnonzero(val).tolist(),model=model))
        assert np.max(abs(p-base[o])/np.maximum(base[o],1e-8))<=.15+1e-7
        result[o]=p;records[o]=dict(training_origins=prior,groups=groups)
    return result,records


def main():
    assert not (OUT/'evaluation/results.json').exists(),'Sunday has been scored; do not refit after seeing the holdout.'
    table=pd.read_csv(OUT/'weekday_train.csv');inputs=pd.read_csv(OUT/'weekday_inference_input.csv')
    assert (pd.to_datetime(table.iloc[:,0]).dt.dayofweek<5).all()
    y=table.iloc[:,1:].to_numpy(float);v=inputs.iloc[:,1:].to_numpy(float)
    assert y.shape==(1438,30) and v.shape==(1440,30);np.testing.assert_array_equal(y,v[:1438])
    pool,fidelity=build_pool(y,v);records={};dual=pool['early_dual_foundation'];r30={}
    for o in ORIGINS:
        prior=mature(o)
        err=np.concatenate([dual[s]-y[s:s+H] for s in prior]) if prior else y[288:o]-y[:o-288]
        scale=np.array([abs(err).mean(),np.sqrt((err*err).mean())]);q,levels=quantiles('timesfm','log',o)
        np.testing.assert_allclose(levels,np.arange(1,10)/10)
        r30[o]=.75*dual[o]+.25*decision(q,scale,.25)
        records[f'r30_{o}']=dict(scale=scale.tolist(),training_origins=prior,cold_start=not prior)
    pool['R30_style_weekday_refit']=r30
    fidelity['R30_style_weekday_refit']=dict(kind='structural_control',description='Original 0.25 dual-risk TimesFM-log correction, but base is dual-foundation rather than old R11.')
    expert_names=['chronos_raw_median','chronos_log_median','timesfm_raw_median','timesfm_log_median',
        'timestral_raw_median','timestral_raw_integral','t0gamma_raw_median','t0gamma_raw_integral',
        't0gamma_log_median','lstm_simple','lstm_legacy_multiscale','weekday_clock_mean']
    ex={o:np.stack([pool[n][o] for n in expert_names],axis=-1) for o in ORIGINS}
    pool[PRIMARY],records['r36']=fit_gate(y,r30,ex)
    fidelity[PRIMARY]=dict(kind='structural_control',description='Same capped three-flow-band worst-day gate and five cell-group exclusion; new weekday expert pool, no original Toto/R11 cascade.')
    for name,targets in [('R38_style_rmse_mape_high',[1,2,4]),('R38_style_relative_three',[2,3,4])]:
        pool[name],records[name]=fit_calibration(y,pool[PRIMARY],targets)
        fidelity[name]=dict(kind='structural_control',description=f'Original five-coefficient constrained calibration targeting {targets}, on new R36-style base.')
    fingerprints={};weekday=[]
    for name,ps in pool.items():
        for o,p in ps.items():
            assert p.shape==(H,30) and np.isfinite(p).all() and (p>=0).all()
            path=OUT/'frozen'/name/f'prediction_{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
            fingerprints[str(path.relative_to(OUT))]=sha(path)
        yy=np.concatenate([y[s:s+H] for s in INNER]);pp=np.concatenate([ps[s] for s in INNER])
        weekday.append(dict(model=name,**dict(zip(METRICS,metrics(yy,pp)))))
    write(OUT/'frozen/fitted_layers.json',records)
    pd.DataFrame(weekday).to_csv(OUT/'frozen/weekday_scores.csv',index=False)
    write(OUT/'frozen/manifest.json',dict(primary=PRIMARY,models=fidelity,expert_names=expert_names,prediction_hashes=fingerprints,
        fit_source_sha256=sha(__file__),training_source_sha256=sha(OUT/'weekday_train.csv'),
        sunday_labels_used=False,official_scores_used=False,original_submissions_exactly_reproduced=False,
        Sunday_selection='All methods fixed before first scoring; winner only descriptive, no tuning from this holdout.'))
    print('FROZEN',len(pool),'recipes; Sunday has NOT been scored.',flush=True)


if __name__=='__main__':main()
