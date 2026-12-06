"""Archived TabICLv2/LightGBM matched features and official TempoPFN, new tracks."""
from pathlib import Path
import sys,os,argparse,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'experts/vendor'))
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from common import *

def table(values,timestamps,origin,cell,context,transform):
    from tabicl.forecast import TimeSeriesDataFrame
    from tabicl.forecast._preprocessing import build_horizon
    from tabicl.forecast.transforms import TimeTransformChain,IndexEncoder,DatetimeEncoder,AutoPeriodicEncoder
    start=max(0,origin-context);y=values[start:origin,cell].copy()
    if transform=='log1p':y=np.log1p(y)
    train=TimeSeriesDataFrame.from_data_frame(pd.DataFrame(dict(item_id=np.zeros(len(y),dtype=np.int64),timestamp=timestamps[start:origin],target=y)))
    test=build_horizon(train,289);assert test.target.isna().all()
    train,test=TimeTransformChain([IndexEncoder(),DatetimeEncoder(),AutoPeriodicEncoder()]).transform(train,test)
    return np.asarray(train.drop(columns='target'),dtype=np.float64),np.asarray(train.target,dtype=np.float64),np.asarray(test.drop(columns='target'),dtype=np.float64)

def tabular(family,origins):
    d=Data()
    for context in [576,1728]:
        for transform in ['raw','log1p']:
            for o in origins:
                dest=RUN/'experts'/family/f'{transform}_uni_c{context}'/str(o);dest.mkdir(parents=True,exist_ok=True)
                if (dest/'complete.json').exists():continue
                try:
                    t=time.perf_counter();pred=[]
                    for j in range(CELLS):
                        x,y,test=table(d.values,d.timestamps,o,j,context,transform)
                        if j==0:
                            changed=d.values.copy();changed[o:]=1e12
                            for a,b in zip((x,y,test),table(changed,d.timestamps,o,j,context,transform)):np.testing.assert_array_equal(a,b)
                        if family=='tabicl':
                            from tabicl import TabICLRegressor
                            m=TabICLRegressor(n_estimators=8,batch_size=8,model_path=str(ROOT/'models/tabicl/tabicl-regressor-v2-20260212.ckpt'),allow_auto_download=False,device='cuda',use_amp=False,use_fa3=False,offload_mode=False,kv_cache=False,random_state=42,n_jobs=4,verbose=False)
                            with torch.inference_mode(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):m.fit(x,y);p=m.predict(test,output_type='median')
                        else:
                            from lightgbm import LGBMRegressor
                            m=LGBMRegressor(objective='regression_l1',n_estimators=150,num_leaves=15,learning_rate=.05,min_child_samples=20,reg_lambda=1,n_jobs=4,random_state=42,deterministic=True,force_col_wise=True,verbosity=-1);m.fit(x,y);p=m.predict(test)
                        if transform=='log1p':p=np.expm1(p)
                        assert np.isfinite(p).all();pred.append(np.maximum(p,0))
                    p=np.stack(pred,axis=1);np.save(dest/'quantiles.npy',p[None]);meta=dict(seconds=time.perf_counter()-t,quantiles=[.5],prefix_inputs_verified=True,shape=[1,289,CELLS],data=d.fingerprint)
                    if o in DEV:meta['dev_scores']={'0.5':evaluate(d,o,p)}
                    write(dest/'complete.json',meta);print('TABULAR_OK',TRACK,family,context,transform,o,meta['seconds'],flush=True)
                except Exception:write(dest/'failure.json',dict(error=traceback.format_exc()));print(traceback.format_exc(),flush=True)

def tempo(origins):
    import yaml
    sys.path.insert(0,str(ROOT/'experts/vendor/tempopfn'))
    from src.models.model import TimeSeriesModel
    from src.data.containers import BatchTimeSeriesContainer
    from src.data.frequency import Frequency,validate_frequency_safety
    config=yaml.safe_load((ROOT/'experts/vendor/tempopfn/configs/example.yaml').read_text())['TimeSeriesModel']
    m=TimeSeriesModel(**config).cuda().eval()
    path=ROOT/'models/tempopfn/models/checkpoint_38M.pth'
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model_state_dict'],strict=True)
    d=Data()
    for context in [288,576,1152]:
        for transform in ['raw','asinh']:
            for o in origins:
                dest=RUN/'experts/tempopfn'/f'{transform}_uni_c{context}'/str(o);dest.mkdir(parents=True,exist_ok=True)
                if (dest/'complete.json').exists():continue
                try:
                    start=max(0,o-context);prefix=d.values[:o];scale=np.maximum(prefix.mean(0),1.)
                    history=prefix[start:].T
                    if transform=='asinh':history=np.arcsinh(history/scale[:,None])
                    assert validate_frequency_safety(d.timestamps[start],history.shape[1]+289,Frequency.T5)
                    all_q=[];tick=time.perf_counter()
                    for j in range(0,CELLS,8):
                        h=torch.as_tensor(history[j:j+8,:,None],dtype=torch.float32,device='cuda');batch=len(h)
                        container=BatchTimeSeriesContainer(history_values=h,future_values=torch.zeros(batch,289,1,device='cuda'),start=[np.datetime64(d.timestamps[start],'ns')]*batch,frequency=[Frequency.T5]*batch)
                        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):r=m(container,drop_enc_allow=False)
                        point=m.scaler.inverse_scale(r['result'].float(),r['scale_statistics'])
                        all_q.append(point[:,:,0,:].cpu().numpy())
                    q=np.concatenate(all_q).transpose(2,1,0).astype(np.float64)
                    if transform=='asinh':q=np.sinh(q)*scale[None,None,:]
                    assert np.isfinite(q).all();q=np.maximum(q,0);np.save(dest/'quantiles.npy',q)
                    meta=dict(seconds=time.perf_counter()-tick,quantiles=[.1,.2,.3,.4,.5,.6,.7,.8,.9],shape=list(q.shape),data=d.fingerprint)
                    if o in DEV:meta['dev_scores']={str(v):evaluate(d,o,q[k]) for k,v in enumerate(meta['quantiles'])}
                    write(dest/'complete.json',meta);print('TEMPO_OK',TRACK,context,transform,o,flush=True)
                except Exception:write(dest/'failure.json',dict(error=traceback.format_exc()));print(traceback.format_exc(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',choices=['tabicl','lightgbm','tempopfn']);p.add_argument('--origins',nargs='+',type=int,default=DEV);a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    tempo(a.origins) if a.model=='tempopfn' else tabular(a.model,a.origins)
