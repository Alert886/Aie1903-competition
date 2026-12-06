"""Extend the already frozen smooth-clock + LoRA champion; fit and score separately."""
from __future__ import annotations
import argparse
import gc
import hashlib
import importlib.metadata as md
import os
import sys
import time
import numpy as np
import pandas as pd
sys.path.insert(0,'/root/aie1903_chronos_lora_20261012/forecast/research_round5_20261012')
from methods import HERE,ROOT,Cache,generate,load_cell217,read,save,sha,row,score_flat


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['fit','score'])
    p.add_argument('--origin',type=int,choices=[720,1008],required=True)
    args=p.parse_args();origin=args.origin
    frozen=read(HERE/'run1/frozen.json')
    assert frozen['champion']=='best_plus_lora'
    assert frozen['formulas']['best_plus_lora']=={'members':['smooth_clock'],'lora_delta':True}
    for n,d in frozen['hashes'].items():assert sha(HERE/n)==d,n
    for stage in ['screen','confirm','audit']:
        r=read(HERE/f'run1/{stage}.json')
        assert next(x for x in r['rows'] if x['name']==frozen['champion'])['passes_gate']
    out=__import__('pathlib').Path(__file__).resolve().parent/'runs/reference';out.mkdir(parents=True,exist_ok=True)
    if origin==1728:
        assert read(out/'1439.json')['candidate']['passes_gate'],'Stress failure closes full-data fitting'
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    from chronos import Chronos2Pipeline
    from transformers import TrainerCallback
    sys.path.insert(0,str(ROOT/'research_round3_20260924'))
    from fast_io_exact import prepared_inputs,predict_chronos_exact
    torch.set_num_threads(4);torch.manual_seed(20261012);np.random.seed(20261012)
    train,test,cols,values=load_cell217(ROOT/'data')
    ts=pd.DatetimeIndex(train.timestamp)
    future=pd.date_range(ts[origin-1]+pd.Timedelta(minutes=5),periods=289,freq='5min')
    history=values[:origin].copy()
    cache=Cache(sha(ROOT/'data/cell_217_train.csv'))
    model_path='/root/aie1903_lstm_20261012/models/chronos-2'
    cfg=read(ROOT/'research_round4_20261012/plan.json')['lora']
    adapter=out/f'adapter_{origin}/finetuned-ckpt'
    start=time.perf_counter()
    if args.mode=='fit':
        record_path=out/f'{origin}_fit.json'
        if record_path.exists():raise FileExistsError(record_path)
        for n,d in cache.manifest['provenance']['weights']['chronos'].items():assert sha(__import__('pathlib').Path(model_path)/n)==d
        model=Chronos2Pipeline.from_pretrained(model_path,device_map='cuda',local_files_only=True)
        model.model.float().eval()
        fresh=predict_chronos_exact(model,history,ts[:origin],future).mean(-1)
        np.testing.assert_allclose(fresh,cache.get('chronos',origin),rtol=1e-6,atol=.1)
        inputs=prepared_inputs(history,ts[:origin],future)
        assert all(torch.isnan(x['future_covariates'][0]).all() for x in inputs)
        trace={'steps':0,'logs':[]}
        class Recorder(TrainerCallback):
            def on_train_begin(self,args,state,control,model=None,**kwargs):
                params={n:p.numel() for n,p in model.named_parameters() if p.requires_grad}
                assert params and all('lora_' in n for n in params)
                trace['trainable_parameters']=sum(params.values())
            def on_step_end(self,args,state,control,**kwargs):
                trace['steps']=state.global_step
                if time.perf_counter()-start>300:raise TimeoutError('Five-minute cap')
            def on_log(self,args,state,control,logs=None,**kwargs):
                if logs:trace['logs'].append({'step':state.global_step,**logs})
        torch.cuda.reset_peak_memory_stats()
        tuned=model.fit(inputs=inputs,prediction_length=289,finetune_mode='lora',
            lora_config={'r':cfg['rank'],'lora_alpha':cfg['alpha'],'target_modules':['self_attention.q','self_attention.v','self_attention.k','self_attention.o','output_patch_embedding.output_layer']},
            context_length=cfg['context_length'],min_past=cfg['min_past'],learning_rate=cfg['learning_rate'],
            num_steps=cfg['num_steps'],batch_size=cfg['batch_size'],output_dir=out/f'adapter_{origin}',
            seed=20261012,data_seed=20261012,report_to='none',disable_tqdm=True,logging_steps=20,callbacks=[Recorder()])
        assert trace['steps']==100 and trace['trainable_parameters']==1206912
        record={'origin':origin,'cfg':cfg,'training':trace,'seconds_including_model_load':time.perf_counter()-start,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'history_sha256':hashlib.sha256(history.tobytes()).hexdigest(),
                'adapter_files':{str(f.relative_to(out)):sha(f) for f in adapter.rglob('*') if f.is_file()},
                'code_sha256':sha(__file__),'score_in_fresh_process_required':True,
                'versions':{n:md.version(n) for n in ['torch','chronos-forecasting','peft','transformers']}}
        save(record_path,record)
        print('FIT_COMPLETE',origin,trace['steps'],flush=True)
        return
    report_path=out/f'{origin}.json'
    if report_path.exists():raise FileExistsError(report_path)
    fit=read(out/f'{origin}_fit.json')
    assert sha(__file__)==fit['code_sha256']
    for n,d in fit['adapter_files'].items():assert sha(out/n)==d
    predictions=[]
    for _ in range(2):
        model=Chronos2Pipeline.from_pretrained(str(adapter),device_map='cuda',local_files_only=True)
        model.model.float().eval()
        assert not any(m.training for m in model.model.modules())
        with torch.inference_mode(),torch.autocast('cuda',enabled=False):
            predictions.append(predict_chronos_exact(model,history,ts[:origin],future).mean(-1))
        del model;gc.collect();torch.cuda.empty_cache()
    np.testing.assert_array_equal(predictions[0],predictions[1])
    base,smoothed,meta=generate(history,origin,['smooth_clock'],cache,read(HERE/'plan.json'))
    factor=base/cache.raw(origin)
    lora_pred=.75*base+.25*.5*(predictions[0]+cache.get('timesfm',origin))*factor
    pred=np.clip(smoothed['smooth_clock']+(lora_pred-base),0,None)
    np.savez_compressed(out/f'{origin}_predictions.npz',base=base,smooth_clock=smoothed['smooth_clock'],lora=lora_pred,chronos_tuned=predictions[0],candidate=pred)
    report={'origin':origin,'champion':frozen['champion'],'reload_max_abs_difference':0.0,
            'prediction_sha256':sha(out/f'{origin}_predictions.npz'),'fit_report_sha256':sha(out/f'{origin}_fit.json'),
            'seconds':time.perf_counter()-start,'history_is_exposed':True,'submitted':False,'adopted':False}
    if origin<1728:
        actual=values[origin:origin+289]
        ref=score_flat(actual,base)
        report.update(reference=ref,candidate=row('best_plus_lora',actual,pred,ref),
                      lora=row('prior_lora_recipe',actual,lora_pred,ref),
                      smooth_clock=row('smooth_clock',actual,smoothed['smooth_clock'],ref),
                      caveat='Repeated historical stress; starts 22:55 and overlaps audit by 2 rows. Not independent.')
    else:
        assert len(test)==289 and pd.DatetimeIndex(test.timestamp).equals(future)
        frame=pd.DataFrame(pred,columns=cols);frame.insert(0,'timestamp',future)
        destination=out/'cell_217_round5_candidate.csv'
        frame.to_csv(destination,index=False)
        report.update(candidate_file=destination.name,candidate_sha256=sha(destination),
                      official_hidden_score='unknown',shape=list(pred.shape))
    save(report_path,report)
    print(report,flush=True)


if __name__=='__main__':main()
