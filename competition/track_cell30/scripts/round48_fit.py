"""Chronological R45-style reconstruction and fixed state correction, without outer scoring."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read, write, sha
from round48_plan import OUT, ORIGINS, OUTER, H, mature
from round41_fit import at_quantile, integral
from round30_decisions import decision
from round36_robust import basis as gate_basis, fit as gate_fit
from round47_calibrate import features as expert_features, fit as residual_fit, predict as residual_predict

METHODS=('state_experts','experts_only','state_only')


def history_features(values, origin, base):
    prefix=np.asarray(values[:origin],float).copy()
    assert prefix.shape==(origin,30) and np.isfinite(prefix).all()
    history_clock=np.arange(origin)%288;future_clock=(origin+np.arange(H))%288
    med=[];spread=[];burst=[];coverage=[]
    for clock in future_clock:
        distance=(history_clock-clock+144)%288-144
        local=prefix[abs(distance)<=6]  # Same clock +/-30min in OBSERVED history only.
        assert len(local)>0
        m=np.median(local,axis=0);lo,hi=np.quantile(local,[.25,.75],axis=0)
        med.append(m);spread.append(np.clip((hi-lo)/np.maximum(m,1),0,2)/2)
        burst.append((local>2*np.maximum(m,1)).mean(0));coverage.append(min(len(local)/65,1))
    med=np.array(med);spread=np.array(spread);burst=np.array(burst)
    last=prefix[-288:];short=prefix[-12:]
    decay=np.exp(-np.arange(H)/72)[:,None]
    momentum=np.clip(np.log((short.mean(0)+1)/(last.mean(0)+1))/np.log(3),-1,1)
    net=np.clip(np.log((short.mean()+1)/(last.mean()+1))/np.log(3),-1,1)
    frequency=(last>2*np.maximum(np.median(last,axis=0),1)).mean(0)
    state=np.stack([
        np.clip(np.log((med+1)/(base+1))/np.log(3),-1,1),spread,burst,
        np.broadcast_to(momentum*decay,base.shape),np.broadcast_to(frequency,base.shape),
        np.broadcast_to(net*decay,base.shape),np.broadcast_to(np.array(coverage)[:,None],base.shape),
        np.broadcast_to((np.arange(H)/288)[:,None],base.shape)],-1)
    assert state.shape==(H,30,8) and np.isfinite(state).all()
    return state


def design(values, origin, base, expert_map, method):
    e=expert_features(base,expert_map,'flow_experts')
    if method=='experts_only':return e
    state=history_features(values,origin,base)
    if method=='state_only':return np.concatenate([e[...,:3],state],-1)
    assert method=='state_experts'
    return np.concatenate([e,state],-1)


def load_quantiles(model,transform,o,expected_hash):
    folder=OUT/f'gpu/foundation/{model}/{transform}/{o}';meta=read(folder/'complete.json')
    assert meta['max_observation']==o-1 and meta['input_sha256']==expected_hash
    q=np.load(folder/'quantiles.npy');levels=np.array(meta['levels'])
    assert q.shape==(len(levels),H,30) and np.isfinite(q).all() and (np.diff(q,axis=0)>=0).all()
    return q,levels


def main():
    assert not (OUT/'frozen.json').exists(), 'Keep the completed forward experiment immutable.'
    plan=read(OUT/'plan.json');assert read(OUT/'gpu/complete.json')['complete']
    prefixes={};pool={};quantiles={};dual={};r30={};reference={};records=[];designs={};risk_design={}
    prediction_hashes={}
    for item in plan['origins']:
        o=item['origin'];path=OUT/f'prefix_{o}.csv';assert sha(path)==item['sha256']
        table=pd.read_csv(path);y=table.iloc[:,1:].to_numpy(float);assert y.shape==(o,30)
        prefixes[o]=y;experts={}
        for model in plan['foundations']:
            for transform in plan['transforms']:
                q,levels=load_quantiles(model,transform,o,item['sha256']);quantiles[model,transform,o]=(q,levels)
                experts[f'{model}_{transform}_median']=at_quantile(q,levels,.5)
                if model in ('timestral','t0gamma') and transform=='raw':experts[f'{model}_raw_integral']=integral(q,levels)
        for family in ('simple','legacy_multiscale'):
            parts=[]
            for seed in plan['neural_seeds']:
                d=OUT/f'gpu/neural/{family}/s{seed}/{o}';meta=read(d/'complete.json')
                assert meta['max_label']<o and meta['input_sha256']==item['sha256']
                parts.append(np.load(d/'prediction.npy'))
            experts[f'lstm_{family}']=np.mean(parts,axis=0)
        experts['clock_mean']=np.stack([y[np.arange(o)%288==(o+h)%288].mean(0) for h in range(H)])
        pool[o]=experts;prior=mature(o)
        assert all(s+H<=o for s in prior)
        cq,cl=quantiles['chronos','raw',o];tq,tl=quantiles['timesfm','raw',o]
        dual[o]=.5*(at_quantile(cq,cl,.45)+at_quantile(tq,tl,.45))
        err=np.concatenate([dual[s]-y[s:s+H] for s in prior]) if prior else y[288:o]-y[:o-288]
        scales=np.array([abs(err).mean(),np.sqrt(np.mean(err**2))]).clip(1.)
        lq,ll=quantiles['timesfm','log',o]
        np.testing.assert_allclose(ll,np.arange(1,10)/10)
        r30[o]=.75*dual[o]+.25*decision(lq,scales,.25)
        ex=np.stack([experts[n] for n in plan['expert_pool']],-1)
        risk_design[o]=gate_basis(r30[o],ex,'flow_worst_day')
        ref=r30[o].copy();ref_groups=[]
        for group in range(5) if prior else []:
            dest=np.arange(30)%5==group;train=~dest;dim=risk_design[o].shape[-1]
            blocks=[(y[s:s+H,train].ravel()/1e6,r30[s][:,train].ravel()/1e6,
                     risk_design[s][:,train].reshape(-1,dim)) for s in prior]
            model=gate_fit(blocks,'flow_worst_day',ex.shape[-1])
            ref[:,dest]+=1e6*(risk_design[o][:,dest]@np.array(model['weights']))
            ref_groups.append(dict(excluded_cells=np.flatnonzero(dest).tolist(),model=model))
        assert np.isfinite(ref).all() and (ref>=0).all()
        dates=pd.date_range(pd.to_datetime(table.iloc[0,0]),periods=o+H,freq='5min')[o:]
        assert (dates.dayofweek<5).all(), 'Weekend route requires separate trained R45 adapter.'
        reference[o]=ref
        rec=dict(origin=o,mature_origins=prior,last_training_label=max(prior)+H-1 if prior else None,
            reference_groups=ref_groups,weekend_adapter_active=False,models={})
        ps={'R45_style_causal_rebuild':ref}
        for method in METHODS:
            designs[method,o]=design(y,o,ref,experts,method);p=ref.copy();groups=[]
            for group in range(5) if prior else []:
                dest=np.arange(30)%5==group;train=~dest
                xx=np.concatenate([designs[method,s][:,train] for s in prior])
                yy=np.concatenate([y[s:s+H,train] for s in prior])
                bb=np.concatenate([reference[s][:,train] for s in prior])
                theta,info=residual_fit(yy,bb,xx)
                p[:,dest]=residual_predict(ref[:,dest],designs[method,o][:,dest],theta)
                groups.append(dict(excluded_cells=np.flatnonzero(dest).tolist(),theta=theta.tolist(),**info))
            ps[method]=p;rec['models'][method]=dict(groups=groups,dimensions=designs[method,o].shape[-1])
        folder=OUT/f'predictions/{o}';folder.mkdir(parents=True,exist_ok=True)
        for name,p in ps.items():
            np.save(folder/f'{name}.npy',p);prediction_hashes[f'{o}/{name}']=sha(folder/f'{name}.npy')
        write(folder/'fit.json',rec);records.append(rec)
        print('FROZEN_ORIGIN',o,'train',prior,flush=True)
    write(OUT/'frozen.json',dict(records=records,prediction_hashes=prediction_hashes,
        primary=plan['primary'],outer_scores_read=False,automatic_submission=False))


if __name__=='__main__':main()
