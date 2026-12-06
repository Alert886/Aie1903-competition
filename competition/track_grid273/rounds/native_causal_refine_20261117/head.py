import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,time
import numpy as np
import lightgbm as lgb
from refine import load,P,OS,H,score

def feature(o,y,base,native,pack,ch):
    b=base[f'final_{o}'];a=np.maximum(b,1);prefix=y[:o-290]
    assert len(prefix)==o-290
    f=[np.log1p(b)]
    for v in [native[f'q50_{o}'],native[f'mean_{o}'],native[f'b100000_{o}'],ch[o]]:
        f.append(np.clip(np.log((np.maximum(v,0)+1)/(b+1)),-3,3))
    f.extend([native[f'p10000_{o}'],native[f'p100000_{o}'],pack[f'nat_p1000000_{o}']])
    past=prefix[-288:].mean(0);last=prefix[-12:].mean(0)
    f.append(np.broadcast_to(np.log1p(past),b.shape))
    f.append(np.broadcast_to(np.clip(np.log((last+1)/(past+1)),-3,3),b.shape))
    f.append(np.broadcast_to((prefix[-288:]<=0).mean(0),b.shape))
    step=np.arange(H);slot=(o-2+step)%288
    for v in [step/288,np.sin(2*np.pi*slot/288),np.cos(2*np.pi*slot/288)]:f.append(np.broadcast_to(v[:,None],b.shape))
    out=np.stack(f,-1).astype(np.float32);assert out.shape==(H,273,14) and np.isfinite(out).all()
    return out

def fit_one(o,y,base,features,weights,profile,save=True):
    prior=[s for s in OS if s<o]
    if not prior:return np.zeros((H,273)),{'cold_start':True,'max_target':None}
    yy=[];bb=[];xx=[];rows=[]
    for s in prior:
        ix=np.arange(s,min(s+H,o));assert ix.max()<o
        yy.append(y[ix-290]);bb.append(base[f'final_{s}'][:len(ix)]);xx.append(features[s][:len(ix)]);rows.extend(ix)
    assert len(set(rows))==len(rows)
    Y=np.concatenate(yy);B=np.concatenate(bb);A=np.maximum(B,1);X=np.concatenate(xx).reshape(-1,14)
    target=((Y-B)/A).ravel();ref=score(Y,B);ca=weights[0]*A/ref[0];cs=weights[1]*A*A/(ref[1]**2)
    for k,mask in enumerate([Y>0,Y>=1e4,Y>=1e5],2):
        ca[mask]+=weights[k]*A[mask]/(Y[mask]*(ref[k]/100)*mask.mean())
    ca=ca.ravel();cs=cs.ravel();scale=ca.mean();ca=ca/scale;cs=cs/scale
    def objective(pred,train):
        e=pred-train.get_label();den=np.sqrt(e*e+.03**2)
        return ca*e/den+cs*e,ca*.03**2/(den**3)+cs
    config={'objective':objective,'verbosity':-1,'num_threads':4,'num_leaves':7,'max_depth':3,'learning_rate':.025,
            'min_data_in_leaf':2000,'lambda_l2':50.,'lambda_l1':.1,'max_bin':63,'seed':1903,'deterministic':True,'force_col_wise':True,'feature_pre_filter':False}
    model=lgb.train(config,lgb.Dataset(X,label=target),num_boost_round=50)
    z=model.predict(features[o].reshape(-1,14),num_threads=4).reshape(H,273)
    if save:
        folder=P/'head_models';folder.mkdir(exist_ok=True);(folder/f'{profile}_{o}.txt').write_text(model.model_to_string(),encoding='utf8')
    return z,{'cold_start':False,'max_target':int(max(rows)),'unique_target_rows':len(rows),'points':len(target),
              'parent_metrics_on_past':ref.tolist(),'max_training_label':int(max(rows)),'profile':profile}

def main():
    t=time.time();y,base,native,pack,ch=load();plan=json.loads((P/'HEAD_PLAN.json').read_text())
    f={o:feature(o,y,base,native,pack,ch) for o in OS};pred={};fits={}
    for name,weights in plan['loss_profiles'].items():
        fits[name]={}
        for o in OS:
            z,meta=fit_one(o,y,base,f,np.array(weights),name);b=base[f'final_{o}']
            delta=np.clip(np.maximum(b,1)*z,-.05*b,.05*b);fits[name][str(o)]=meta
            for scale in plan['output_scales']:pred[f'{name}_s{scale}_{o}']=b+scale*delta
            print('HEAD',name,o,json.dumps(meta),round(time.time()-t,2),flush=True)
    (P/'head_frozen_fits.json').write_text(json.dumps(fits,indent=2))
    np.savez_compressed(P/'head_predictions.npz',**pred)
    results={};yy=np.concatenate([y[o-290:o-290+H] for o in OS[:-1]]);bb=np.concatenate([base[f'final_{o}'] for o in OS[:-1]])
    for name in plan['loss_profiles']:
        for scale in plan['output_scales']:
            n=f'{name}_s{scale}';wins={}
            for o in OS[:-1]:
                yt=y[o-290:o-290+H];m=score(yt,pred[f'{n}_{o}']);b=score(yt,base[f'final_{o}'])
                wins[str(o)]={'metrics':m.tolist(),'gain_latest_pct':(100*(1-m/b)).tolist()}
            m=score(yy,np.concatenate([pred[f'{n}_{o}'] for o in OS[:-1]]));g=100*(1-m/score(yy,bb))
            passed=bool((g>.0001).all() and (np.array([r['gain_latest_pct'] for r in wins.values()])>=-1e-8).all() and (np.array(wins['1439']['gain_latest_pct'])>0).all())
            wins['pooled']={'metrics':m.tolist(),'gain_latest_pct':g.tolist()};wins['passed_gate']=passed;results[n]=wins
            print('RESULT',n,json.dumps(wins),flush=True)
    eligible=[n for n,r in results.items() if r['passed_gate']]
    selected=max(eligible,key=lambda n:min(results[n]['pooled']['gain_latest_pct'])) if eligible else None
    report={'selected':selected,'results':results,'metric_order':['MAE','RMSE','MAPE','masked_1e4','masked_1e5'],'baseline':'exact_current_6origin','elapsed_sec':time.time()-t,'history_independent':False}
    (P/'head_results.json').write_text(json.dumps(report,indent=2));print('SELECTED',selected,flush=True)

if __name__=='__main__':main()
