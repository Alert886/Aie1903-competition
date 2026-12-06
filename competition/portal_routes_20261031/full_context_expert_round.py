"""Matched full-history Toto ablation, with/without known calendar covariates."""
import time
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from common import *
from experts import native
from distribution_decision_round import prefix_scales,decision
from quantile_risk_round import correction

ORIGINS=[576,720,864,1008,1152,1439,1728]
ARMS=['full_history','full_history_calendar']

def calendar(times):
    phase=(times.hour*60+times.minute).to_numpy()/1440
    week=(times.dayofweek.to_numpy()+phase)/7
    return np.stack([np.sin(2*np.pi*phase),np.cos(2*np.pi*phase),
        np.sin(2*np.pi*week),np.cos(2*np.pi*week),(times.dayofweek>=5).astype(float)])

def main():
    d=Data();out=RUN/'full_context_expert_20261101';native.settings()
    reg=dict(source=sha(__file__),arms=ARMS,max_context=1728,patch_alignment=32,
        calendar=['daily_sin','daily_cos','weekly_sin','weekly_cos','weekend'],
        model='Datadog/Toto-2.0-2.5B',revision='51a2812bbe449437c01b79c0e425ed578f335f5b',
        point_decision='same retained paired decision, no new weight search',exposed_history=True,
        data=d.fingerprint,official_scores_used_in_fitting=False)
    path=out/'registration.json'
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    model=native.load('toto25b');rows=[]
    for arm in ARMS:
        folder=out/arm;folder.mkdir(exist_ok=True);scores=[];refs=[];parents=[];records=[]
        for o in ORIGINS:
            qpath=folder/f'quantiles_{o}.npy';reused=arm=='full_history' and o<=1152
            if qpath.exists():q=np.load(qpath);elapsed=None;peak=None
            elif reused:
                q=np.load(RUN/'toto25b_fixed_20261101'/f'quantiles_{o}.npy');np.save(qpath,q);elapsed=0.;peak=0
            else:
                n=o//32*32;start=o-n
                x=torch.as_tensor(d.values[start:o].T.copy()[None],device='cuda',dtype=torch.float32)
                inputs=dict(target=x,target_mask=torch.ones_like(x,dtype=torch.bool),series_ids=torch.zeros(x.shape[:2],device='cuda',dtype=torch.long))
                if arm.endswith('calendar'):
                    known=torch.as_tensor(calendar(d.timestamps[start:o+289])[None],device='cuda',dtype=torch.float32)
                    inputs.update(known_dynamic=known,known_dynamic_mask=torch.ones_like(known,dtype=torch.bool),
                        known_dynamic_series_ids=torch.zeros(known.shape[:2],device='cuda',dtype=torch.long))
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
                with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
                    raw=model.forecast(inputs,horizon=289,decode_block_size=None,has_missing_values=False)
                assert raw.shape==(9,1,CELLS,289),raw.shape
                q=np.maximum(raw[:,0].float().cpu().numpy().transpose(0,2,1).astype('float64'),0)
                torch.cuda.synchronize();elapsed=time.perf_counter()-tick;peak=torch.cuda.max_memory_allocated()
                assert np.isfinite(q).all();np.save(qpath,q)
                del raw,inputs,x
                if arm.endswith('calendar'):del known
                torch.cuda.empty_cache()
            b=np.load(RUN/'reference_recovery_20261101'/f'latest_{o}.npy')
            scales,frequency=prefix_scales(d.values[:o])
            expert=decision(q,scales,frequency)
            reliability=1/(1+np.maximum(q[6]-q[2],0)/np.maximum(b,THRESHOLDS[0]))
            a=b+.25*reliability*np.clip(expert-b,-.25*b,.25*b)
            c=b+2.5*correction(b,q,'uncertainty_shrink')
            if TRACK=='grid273':p=.5*(a+c)
            else:
                prior=np.load(RUN/'calendar_shrinkage_20261101/latest'/f'prediction_{o}.npy')
                p=np.maximum(a+prior-b,0)
            np.save(folder/f'prediction_{o}.npy',p)
            records.append(dict(origin=o,context=o//32*32,reused_identical_context=reused,
                seconds=elapsed,peak_memory_bytes=peak,crossed_quantile_pairs=int((np.diff(q,axis=0)<-1e-6).sum())))
            if o<1728:
                scores.append(evaluate(d,o,p));refs.append(evaluate(d,o,b))
                parents.append(evaluate(d,o,np.load(RUN/'paired_decision_20261101'/f'prediction_{o}.npy')))
            print('FULL_CONTEXT',TRACK,arm,o,elapsed,peak,flush=True)
        r=compare(scores,refs);vs_parent=compare(scores,parents);valid=qualifies(r,6)
        replay=read(RUN/'reference_recovery_20261101/result.json')['latest_csv_replay']['close']
        row=dict(arm=arm,comparison=r,vs_parent=vs_parent,records=records,
            qualifies_vs_rebuilt=valid,reference_reproduced=replay,qualifies_historical=valid and replay)
        rows.append(row)
        if valid:csv(d,p,folder/f'{TRACK}_{arm}_research.csv')
        write(out/'result.json',dict(rows=rows,complete=len(rows)==len(ARMS),exposed_history=True))
        print('FULL_CONTEXT_RESULT',TRACK,arm,r,vs_parent,flush=True)
    del model;torch.cuda.empty_cache()

if __name__=='__main__':main()
