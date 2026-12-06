"""Fixed local TabICLv2 and feature-matched L1 trees; no training of foundation weights."""
from pathlib import Path
import os,sys,time,json,hashlib,argparse,importlib.metadata as metadata
for key,val in {'CUBLAS_WORKSPACE_CONFIG':':4096:8','HF_HUB_DISABLE_TELEMETRY':'1','DO_NOT_TRACK':'1','TABPFN_DISABLE_TELEMETRY':'1','HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4'}.items():os.environ[key]=val
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'innovation_20261018'));import common as c
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,obj):c.write_json(p,obj)
def guard(checkpoint=True):
    p=read(ROOT/'protocol.json');r=read(ROOT/'source_registration.json')
    assert r['protocol_sha256']==c.sha(ROOT/'protocol.json')
    for path,digest in r['source_sha256'].items():assert c.sha(P/path)==digest,path
    assert p['data']==c.Data().fingerprint
    if checkpoint:
        m=p['model'];path=ROOT/'checkpoint'/m['filename'];assert path.stat().st_size==m['bytes'] and c.sha(path)==m['sha256']
    return p
def settings():
    import torch
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.manual_seed(42)
def table(values,timestamps,origin,cell,cfg):
    import pandas as pd
    from tabicl.forecast import TimeSeriesDataFrame
    from tabicl.forecast._preprocessing import build_horizon
    from tabicl.forecast.transforms import TimeTransformChain,IndexEncoder,DatetimeEncoder,AutoPeriodicEncoder
    start=max(0,origin-576) if cfg['context']=='c576' else 0
    y=np.array(values[start:origin,cell],dtype=np.float64,order='C')
    if cfg['transform']=='log1p':y=np.log1p(y)
    df=pd.DataFrame(dict(item_id=np.zeros(len(y),dtype=np.int64),timestamp=timestamps[start:origin],target=y))
    train=TimeSeriesDataFrame.from_data_frame(df);test=build_horizon(train,289);assert test.target.isna().all()
    chain=TimeTransformChain([IndexEncoder(),DatetimeEncoder(),AutoPeriodicEncoder()]);train,test=chain.transform(train,test)
    assert test.target.isna().all();assert np.array_equal(test.index.get_level_values('timestamp').to_numpy(),np.asarray(timestamps[origin:origin+289]))
    X=np.asarray(train.drop(columns='target'),dtype=np.float64,order='C');Y=np.asarray(train.target,dtype=np.float64);Xtest=np.asarray(test.drop(columns='target'),dtype=np.float64,order='C')
    assert np.isfinite(X).all() and np.isfinite(Y).all() and np.isfinite(Xtest).all() and Xtest.shape[0]==289
    return X,Y,Xtest,list(train.drop(columns='target').columns)
def inverse(pred,transform):
    a=np.asarray(pred,dtype=np.float64)
    with np.errstate(over='raise',invalid='raise'):
        if transform=='log1p':a=np.expm1(a)
    assert np.isfinite(a).all();return np.maximum(a,0)
def estimate(X,y,Xtest,family,device='cpu',seed=42):
    if family=='tabicl':
        import torch
        from tabicl import TabICLRegressor
        model=TabICLRegressor(n_estimators=8,batch_size=8,model_path=str(ROOT/'checkpoint/tabicl-regressor-v2-20260212.ckpt'),allow_auto_download=False,device=device,use_amp=False,use_fa3=False,offload_mode=False,kv_cache=False,random_state=seed,n_jobs=4,verbose=False)
        with torch.inference_mode(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):model.fit(X,y);pred=model.predict(Xtest,output_type='median')
    else:
        assert family=='lightgbm'
        from lightgbm import LGBMRegressor
        model=LGBMRegressor(objective='regression_l1',n_estimators=150,num_leaves=15,learning_rate=.05,min_child_samples=20,reg_lambda=1,n_jobs=4,random_state=42,deterministic=True,force_col_wise=True,verbosity=-1)
        model.fit(X,y);pred=model.predict(Xtest)
    assert pred.shape==(289,) and np.isfinite(pred).all();return pred
def feature_hash(parts):return hashlib.sha256(b''.join(np.ascontiguousarray(x).tobytes() for x in parts[:3])).hexdigest()
def cpu_smoke():
    import pandas as pd
    p=guard(True);settings();rng=np.random.default_rng(42);t=np.arange(1009);v=(1e6+2e5*np.sin(2*np.pi*t/288)+rng.normal(0,1e4,len(t)))[:,None];stamps=pd.date_range('2024-11-30 23:00',periods=len(t),freq='5min');rows=[]
    for cfg in p['inputs']:
        a=table(v,stamps,720,0,cfg);changed=v.copy();changed[720:]=1e12;b=table(changed,stamps,720,0,cfg);assert all(np.array_equal(x,y) for x,y in zip(a[:3],b[:3]));assert a[3]==b[3]
        for family in ['tabicl','lightgbm']:
            start=time.perf_counter();raw=estimate(*a[:3],family,'cpu');again=estimate(*b[:3],family,'cpu');assert np.array_equal(raw,again),(cfg,family,float(abs(raw-again).max()));out=inverse(raw,cfg['transform'])
            rows.append(dict(config=cfg,family=family,train_shape=list(a[0].shape),future_shape=list(a[2].shape),columns=a[3],feature_sha256=feature_hash(a),pred_shape=list(out.shape),repeat_reload_max_error=0,step289_error=0,seconds=time.perf_counter()-start));print('CPU_SMOKE',cfg['name'],family,flush=True)
    versions={n:metadata.version(n) for n in ['tabicl','torch','numpy','pandas','scipy','scikit-learn','statsmodels','einops','lightgbm']}
    write(ROOT/'runs/cpu_smoke.json',dict(passed=True,synthetic_only=True,no_competition_score_read=True,rows=rows,versions=versions,protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json')))
def run(mode):
    import torch
    p=guard(True);assert read(ROOT/'runs/cpu_smoke.json')['passed'];settings();data=c.Data();configs=p['inputs'];origins=c.DEV
    if mode=='confirmation':
        f=read(ROOT/'runs/frozen.json');assert f['selected'];needed={r['structure'] for r in f['selected']};origins=c.CONF+[1728]
    else:needed=set(p['structures'])
    rows=[]
    for cfg in configs:
        for o in origins:
            tables=[table(data.values,data.timestamps,o,j,cfg) for j in range(217)]
            changed=data.values.copy();changed[o:]=1e12
            for j,a in enumerate(tables):
                b=table(changed,data.timestamps,o,j,cfg);assert feature_hash(a)==feature_hash(b)
            for family in ['tabicl','lightgbm']:
                name=family+'_'+cfg['name']
                if name not in needed:continue
                out=ROOT/'runs/forecasts'/name/f'{o}.npy';assert not out.exists();device='cuda' if family=='tabicl' else 'cpu'
                if device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter();raw=np.stack([estimate(*a[:3],family,device) for a in tables],axis=1);prediction=inverse(raw,cfg['transform'])
                if device=='cuda':torch.cuda.synchronize()
                seconds=time.perf_counter()-start;out.parent.mkdir(parents=True,exist_ok=True);np.save(out,prediction)
                check=estimate(*tables[0][:3],family,device);assert np.array_equal(check,raw[:,0]);meta=dict(config=cfg,family=family,origin=o,seed=42,sha256=c.sha(out),shape=list(prediction.shape),seconds=seconds,peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,feature_sha256=[feature_hash(a) for a in tables],protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json'),reload_first_cell_max_error=0,future_mutation_all217_features_exact=True)
                write(out.with_suffix('.json'),meta);rows.append(meta);print('FORECAST',name,o,seconds,flush=True)
    write(ROOT/'runs'/f'{mode}_runtime.json',dict(completed=True,rows=rows,protocol_sha256=c.sha(ROOT/'protocol.json')))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['cpu_smoke','dev','confirmation']);a=ap.parse_args();cpu_smoke() if a.mode=='cpu_smoke' else run(a.mode)
