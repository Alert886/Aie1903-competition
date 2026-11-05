"""Cross-series Chronos inference with preserved adapters and causal inputs."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HOME']='/ai/aie1903/.cache/huggingface'
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import sys,json,traceback,time,gc
import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
from train_temporal_fusion_20261106 import OLD,PREV,score,write,sha,ORIGINS,PRIMARY,H
LORA=BASE/'work/cell30_chronos_lora_v1'
OUT=BASE/'work/cell30_cross_cell_chronos_20261106_v1'
LEVELS=np.arange(1,10)/10
MODES=['joint_cells','joint_with_total']

def forecast(pipeline,values,dates,o,mode):
    observed=np.array(values[:o],dtype='float32',order='C',copy=True)
    phase=np.asarray(dates.hour*60+dates.minute)*2*np.pi/1440
    frames=[];future=[]
    targets=[observed[:,cell] for cell in range(30)]
    if mode=='joint_with_total':targets.append(observed.sum(1))
    for cell,target in enumerate(targets):
        frames.append(pd.DataFrame(dict(id=str(cell),timestamp=dates[:o],target=target,sin_tod=np.sin(phase[:o]),cos_tod=np.cos(phase[:o]))))
        future.append(pd.DataFrame(dict(id=str(cell),timestamp=dates[o:o+H],sin_tod=np.sin(phase[o:o+H]),cos_tod=np.cos(phase[o:o+H]))))
    with torch.inference_mode():
        table=pipeline.predict_df(pd.concat(frames),future_df=pd.concat(future),prediction_length=H,
          quantile_levels=LEVELS.tolist(),id_column='id',timestamp_column='timestamp',target='target',
          context_length=2048,batch_size=96,cross_learning=True)
    q=np.stack([table.pivot(index='timestamp',columns='id',values=str(level) if str(level) in table else level)
                .reindex(index=dates[o:o+H],columns=[str(c) for c in range(30)]).to_numpy() for level in LEVELS])
    q=np.sort(np.maximum(q.astype(float),0),axis=0)
    assert q.shape==(9,H,30) and np.isfinite(q).all()
    return q

def predict_all():
    frame=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_train.csv');y=frame.iloc[:,1:].to_numpy(float)
    dates=pd.date_range(pd.to_datetime(frame.iloc[0,0]),periods=1728+H,freq='5min')
    tasks=[('frozen',BASE/'models/chronos2',ORIGINS)]
    for o in ORIGINS[1:]:
        for seed in [42,1903]:
            meta=json.loads((LORA/f'predictions/{o}/step300/s{seed}/complete.json').read_text())
            assert meta['max_training_label']<o and meta['adapter_sha256']==sha(LORA/meta['adapter']/'adapter_model.safetensors')
            tasks.append((f'adapted_s{seed}',LORA/meta['adapter'],[o]))
    for tag,path,origins in tasks:
        model=None
        for o in origins:
            for mode in MODES:
                target=OUT/f'quantiles/{o}/{mode}/{tag}'
                if (target/'complete.json').exists():continue
                if model is None:model=Chronos2Pipeline.from_pretrained(path,local_files_only=True,device_map='cuda')
                q=forecast(model,y,dates,o,mode)
                changed=np.vstack([y,np.full((H,30),1e12)]);changed[o:]=1e12
                np.testing.assert_array_equal(q,forecast(model,changed,dates,o,mode))
                target.mkdir(parents=True,exist_ok=True);np.save(target/'quantiles.npy',q)
                write(target/'complete.json',dict(origin=o,max_observation=o-1,mode=mode,model=str(path),
                    input_sha256=sha(OLD/f'round48_cell30_causal_state_20261104/prefix_{o}.csv'),future_mutation_equal=True,
                    levels=LEVELS.tolist(),prediction_sha256=sha(target/'quantiles.npy')))
                print('CROSS_CELL_PREDICTED',o,mode,tag,flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    return y,frame

def main():
    if not (OUT/'plan.json').exists():
        write(OUT/'plan.json',dict(source_sha256=sha(__file__),origins=ORIGINS,primary=PRIMARY,modes=MODES,
          update='Enable Chronos cross_learning across 30 cells, with optional observed total series; frozen and previously fitted300-step adapters, two seed mean',
          fusion='Previous LoRA or learned_mae04 parent; 5% median blend, 25% capped innovation versus old frozen or old independent adapter',
          cold='Origin336 frozen weights; no new adaptation claimed',history_previously_explored=True,independent_hidden_test=False,automatic_submission=False))
    y,frame=predict_all()
    template=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    anchors={o:np.load(PREV/f'features/{o}/anchor.npy') for o in ORIGINS}
    parents=dict(anchor=anchors,learned={o:np.load(PREV/f'predictions/{o}/full_mae04.npy') for o in ORIGINS})
    specs={f'{mode}_{parent}_{method}':dict(mode=mode,parent=parent,method=method) for mode in MODES for parent in parents for method in ['blend05','delta_frozen25','delta_adapted25']}
    predictions={name:{} for name in specs};single={mode:{} for mode in MODES};frozen={}
    for o in ORIGINS:
        frozen[o]=np.load(OLD/f'round48_cell30_causal_state_20261104/gpu/foundation/chronos/raw/{o}/quantiles.npy')[4]
        independent=frozen[o] if o==336 else np.mean([np.load(LORA/f'predictions/{o}/step300/s{seed}/quantiles.npy')[4] for seed in [42,1903]],axis=0)
        for mode in MODES:
            expert=np.load(OUT/f'quantiles/{o}/{mode}/frozen/quantiles.npy')[4] if o==336 else np.mean([np.load(OUT/f'quantiles/{o}/{mode}/adapted_s{seed}/quantiles.npy')[4] for seed in [42,1903]],axis=0)
            single[mode][o]=expert
            for name,v in specs.items():
                if v['mode']!=mode:continue
                b=parents[v['parent']][o]
                if v['method']=='blend05':p=.95*b+.05*expert
                else:p=b+.25*np.clip(expert-(frozen[o] if v['method']=='delta_frozen25' else independent),-.1*b,.1*b)
                predictions[name][o]=np.maximum(p,1)
                path=OUT/f'predictions/{o}/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,predictions[name][o])
    rows=[dict(model=name,**score(y,p,anchors)) for name,p in predictions.items()]
    standalone=[dict(model=mode,**score(y,p,frozen)) for mode,p in single.items()]
    for name,p in predictions.items():
        table=template.copy();table.iloc[:,1:]=p[1728];target=OUT/f'submissions/CELL30_CROSS_{name}.csv';target.parent.mkdir(parents=True,exist_ok=True);table.to_csv(target,index=False,float_format='%.10f')
    result=dict(status='complete',variants=rows,standalone=standalone,specs=specs,
        gate_passed=[r['model'] for r in rows if r['comprehensive_gate_passed']],history_previously_explored=True,independent_hidden_test=False,automatic_submission=False)
    write(OUT/'evaluation.json',result)
    print('RESULT',json.dumps(dict(gate_passed=result['gate_passed'],rows=rows),ensure_ascii=False),flush=True)
if __name__=='__main__':
    try:main()
    except Exception:write(OUT/'failure.json',dict(error=traceback.format_exc()));raise
