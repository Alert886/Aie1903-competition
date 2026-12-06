"""Matched weekday-only Chronos controls: uniform versus volume-weighted sampling."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='8'
from pathlib import Path
import time,json
import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
from chronos.chronos2.preprocess import from_data_frame
from solve_native import score

P=Path(__file__).resolve().parent
ORIGINS=[861,1150,1439,1728]; H=289

def main():
    t0=time.time();df=pd.read_csv(P/'inputs/weekday_train.csv'); y=df.iloc[:,1:].to_numpy(float)
    assert y.shape==(1438,273)
    ts=pd.date_range('2024-12-02',periods=1438+H,freq='5min')
    assert np.array_equal(pd.to_datetime(df.iloc[:,0]).to_numpy(),ts[:len(y)].to_numpy())
    slots=np.arange(len(ts))%288
    cal={f'{f}{k}':v(2*np.pi*k*slots/288).astype(np.float32) for k in [1,2] for f,v in [('sin',np.sin),('cos',np.cos)]}
    config={'profiles':['uniform','volume'],'data':'weekday1438 only','sampling':'ceil(clip(sqrt(prefix_mean/median_prefix_mean),1,8))',
            'transform':'raw / 1e6','steps':160,'lr':1e-5,'batch':64,'seed':1903,
            'blend':'.25 new median; high-flow sigmoid gate at 100000 with log10 width .2; GPU1 parent',
            'no_sunday_new_training':True,'old_parent_exposure':True,'audit_already_reused':True}
    (P/'volume_plan.json').write_text(json.dumps(config,indent=2))
    pipe=Chronos2Pipeline.from_pretrained('/ai/aie1903/models/chronos2',device_map='cuda',dtype=torch.bfloat16)
    levels=np.array(pipe.model.chronos_config.quantiles)
    print('native levels',levels.tolist(),flush=True)
    qi=int(np.where(np.isclose(levels,.5))[0][0])
    ta=np.load(P/'inputs/teammate_aligned.npz'); pred={};prov={}
    for o in ORIGINS:
        n=o-290;hist=y[:n]; rows=[];fut=[]
        for gi in range(273):
            row={'item_id':f'g{gi:03d}','timestamp':ts[:n],'target':(hist[:,gi]/1e6).astype(np.float32)}
            fu={'item_id':f'g{gi:03d}','timestamp':ts[n:n+H]}
            for k,v in cal.items():row[k]=v[:n];fu[k]=v[n:n+H]
            rows.append(pd.DataFrame(row));fut.append(pd.DataFrame(fu))
        train=pd.concat(rows,ignore_index=True);future=pd.concat(fut,ignore_index=True)
        inputs=from_data_frame(train,target_columns=['target'],prediction_length=H,known_covariates_names=list(cal))
        pin=from_data_frame(train,target_columns=['target'],prediction_length=H,future_df=future)
        for gi in range(273):
            np.testing.assert_allclose(np.asarray(inputs[gi]['context'][0]).reshape(-1),hist[:,gi]/1e6,rtol=1e-6,atol=1e-7)
        mean=hist.mean(0);counts=np.ceil(np.clip(np.sqrt(mean/max(np.median(mean),1)),1,8)).astype(int)
        assert len(inputs)==273
        prov[str(o)]={'max_training_row_original':o-1,'min_training_row_original':290,'replicas':counts.tolist()}
        for profile in ['uniform','volume']:
            torch.manual_seed(1903);np.random.seed(1903)
            fit_inputs=inputs if profile=='uniform' else [item for i,item in enumerate(inputs) for _ in range(counts[i])]
            ft=pipe.fit(inputs=fit_inputs,prediction_length=H,finetune_mode='full',context_length=min(1152,n-H),
                        learning_rate=1e-5,num_steps=160,batch_size=64,min_past=96,
                        output_dir=str(P/f'volume_checkpoints/{profile}_{o}'),remove_printer_callback=True)
            arr=ft.predict(pin,prediction_length=H,batch_size=128,cross_learning=True)
            q=np.maximum(np.stack([a[0].float().cpu().numpy() for a in arr],-1)*1e6,0)
            pred[f'q_{profile}_{o}']=q
            gp=ta[f'{o}_GPU1'].astype(float)
            gate=1/(1+np.exp(-(np.log10(gp+1)-5)/.2))
            pred[f'{profile}_{o}']=np.maximum(gp+.25*gate*np.clip(q[qi]-gp,-.5*gp,.5*gp),0)
            del ft;torch.cuda.empty_cache()
            print('DONE TRAIN',profile,o,round(time.time()-t0,1),flush=True)
        np.savez_compressed(P/'volume_predictions.npz',levels=levels,**pred)
    results={'config':config,'provenance':prov,'candidates':{}}
    for profile in ['uniform','volume']:
        rs={}
        for o in ORIGINS[:-1]:
            yy=y[o-290:o-290+H];m=score(yy,pred[f'{profile}_{o}']);b=score(yy,ta[f'{o}_GPU1'])
            rs[str(o)]={'metrics':m.tolist(),'gain_gpu1_pct':(100*(1-m/b)).tolist()}
        yy=np.concatenate([y[o-290:o-290+H] for o in ORIGINS[:-1]])
        pp=np.concatenate([pred[f'{profile}_{o}'] for o in ORIGINS[:-1]])
        bb=np.concatenate([ta[f'{o}_GPU1'] for o in ORIGINS[:-1]])
        m=score(yy,pp);b=score(yy,bb)
        rs['pooled']={'metrics':m.tolist(),'gain_gpu1_pct':(100*(1-m/b)).tolist()}
        results['candidates'][profile]=rs;print(profile,json.dumps(rs),flush=True)
    (P/'volume_result.json').write_text(json.dumps(results,indent=2));print('DONE ALL',flush=True)

if __name__=='__main__':main()
