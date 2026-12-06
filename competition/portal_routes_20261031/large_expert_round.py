"""One fixed Toto 2.0 2.5B zero-shot expert; two preregistered fusion policies."""
import time
import numpy as np
from common import *
from experts import native
from sequential_fusion import fit

ORIGINS=[576,720,864,1008,1152,1439,1728]
OUT=RUN/'toto25b_fixed_20261101'
CFG=dict(name='raw_joint_c1152',transform='raw',group='joint',context=1152,calendar=False)


def main():
    d=Data();OUT.mkdir(parents=True,exist_ok=True)
    registration=dict(repo='Datadog/Toto-2.0-2.5B',revision='51a2812bbe449437c01b79c0e425ed578f335f5b',
          source=sha(__file__),native_source=sha(ROOT/'experts/native.py'),config=CFG,
          decision='mean(q40,q50)',policies=['fixed_weight_0.1','past_visible_weight_cap_0.25'],
          residual_clip=.25,pretrained=True,finetuning=False,data=d.fingerprint,
          model_card='https://huggingface.co/Datadog/Toto-2.0-2.5B',exposed_history=True)
    path=OUT/'registration.json'
    if path.exists():assert read(path)==registration
    else:write(path,registration)
    native.settings();model=native.load('toto25b')
    experts={};timing=[]
    for o in ORIGINS:
        p=OUT/f'point_{o}.npy'
        if not p.exists():
            x,scale=native.inputs(d.values,o,CFG,'toto25b')
            changed=d.values.copy();changed[o:]=1e12
            xx,ss=native.inputs(changed,o,CFG,'toto25b')
            np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(scale,ss)
            native.torch.cuda.synchronize();tick=time.perf_counter()
            q,levels=native.forward(model,'toto25b',x,CFG,None)
            q=native.inverse(q,scale,'raw')
            assert np.isclose(levels[3],.4) and np.isclose(levels[4],.5)
            native.torch.cuda.synchronize();timing.append(dict(origin=o,seconds=time.perf_counter()-tick))
            np.save(OUT/f'quantiles_{o}.npy',q);np.save(p,.5*(q[3]+q[4]))
            print('TOTO25B',TRACK,o,timing[-1]['seconds'],flush=True)
        experts[o]=np.load(p)
    del model;native.torch.cuda.empty_cache()
    bases={o:np.load(RUN/'reference_recovery_20261101'/f'latest_{o}.npy') for o in ORIGINS}
    deltas={o:np.clip(experts[o]-bases[o],-.25*bases[o],.25*bases[o]) for o in ORIGINS}
    ref=[evaluate(d,o,bases[o]) for o in ORIGINS[:-1]]
    standalone=compare([evaluate(d,o,experts[o]) for o in ORIGINS[:-1]],ref)
    rows=[]
    for policy in ['fixed_weight_0.1','past_visible_weight_cap_0.25']:
        folder=OUT/policy;folder.mkdir(exist_ok=True);scores=[];fits=[]
        for o in ORIGINS:
            if policy=='fixed_weight_0.1':
                p=bases[o]+.1*deltas[o];info=dict(weight=.1)
            else:
                past=[s for s in ORIGINS if s<o]
                if not past:p=bases[o];info=dict(weight=0.,max_label=None)
                else:
                    yy=[];bb=[];dd=[];times=[];leads=[]
                    for s in past:
                        n=min(289,o-s);yy.append(d.values[s:s+n]);bb.append(bases[s][:n]);dd.append(deltas[s][:n,...,None])
                        times.extend(range(s,s+n));leads.extend(range(n))
                    ts=np.array(times);unique,counts=np.unique(ts,return_counts=True);w=1/counts[np.searchsorted(unique,ts)]
                    beta,solver=fit(np.concatenate(yy),np.concatenate(bb),np.concatenate(dd),w)
                    delta=beta[0]*deltas[o];delta[~np.isin(np.arange(289),leads)]=0
                    p=bases[o]+delta;info=dict(weight=float(beta[0]),max_label=int(ts.max()),**solver)
                    assert ts.max()<o
            np.save(folder/f'prediction_{o}.npy',p);fits.append(dict(origin=o,**info))
            if o<1728:scores.append(evaluate(d,o,p))
        comparison=compare(scores,ref)
        exact=read(RUN/'reference_recovery_20261101/result.json')['latest_csv_replay']['close']
        accepted=exact and qualifies(comparison,6)
        row=dict(policy=policy,comparison=comparison,fits=fits,qualifies_historical=accepted,
                 goal_1pct=accepted and comparison['gain_percent']>=1)
        rows.append(row)
        if accepted:csv(d,p,folder/f'{TRACK}_toto25b_candidate.csv')
        print('TOTO_FUSION',TRACK,row,flush=True)
    write(OUT/'result.json',dict(standalone=standalone,policies=rows,inference_timing=timing,
          warning='Fixed model and policies, but exposed historical intervals; official improvement remains unverified.'))


if __name__=='__main__':main()
