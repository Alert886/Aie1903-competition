import os
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('WANDB_MODE','disabled')
import random,time,importlib,importlib.metadata,platform
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from accelerate.utils import extract_model_from_parallel
from peft import PeftModel
from chronos import Chronos2Pipeline
from chronos.chronos2.dataset import Chronos2Dataset,DatasetMode
import chronos.chronos2.pipeline as pipeline_module
import lora_core34 as core
HERE=Path(__file__).resolve().parent
GENERAL=core.WEIGHTS
sha=core.sha;read=core.read;write=core.write;free=core.free
def load(p):return Chronos2Pipeline.from_pretrained(str(p),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
def packet(o):
    p=HERE/'inputs'/f'{o}.npz';m=read(p.with_suffix('.json'))
    assert sha(p)==m['input_sha256'] and sha(HERE/'PREDECLARED.json')==m['plan_sha256']
    assert not m['current_forecast_truth_present'] and m['no_new_sunday_access'] and m['max_observation_original']==o-1
    with np.load(p,allow_pickle=False) as f:return f['history'].copy(),f['timestamps'].copy(),f['future_timestamps'].copy(),m
def fit_aux(h,times,folder,steps):
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir(parents=True);core.WEIGHTS=GENERAL
    torch.manual_seed(1903);torch.cuda.manual_seed_all(1903);np.random.seed(1903);random.seed(1903)
    aux=h[:,30:217];assert aux.shape==(len(h),187)
    items=core.prepared(aux,times,187);item=items[0]
    np.savez_compressed(folder/'prepared.npz',context=item['context'].numpy(),future_covariates=item['future_covariates'].numpy())
    base=load(GENERAL);old=pipeline_module.Chronos2Dataset;draws=[]
    class AuxiliaryDataset(Chronos2Dataset):
        def _construct_slice(self,input_idx):
            if self.mode!=DatasetMode.TRAIN:return super()._construct_slice(input_idx)
            shadow=np.random.RandomState();shadow.set_state(np.random.get_state());full=self.inputs[input_idx]['context']
            cut=int(shadow.randint(self.min_past,full.shape[-1]-self.prediction_length+1))
            result=super()._construct_slice(input_idx);context,target,cov,nt=result
            assert nt==187 and target.shape==(189,289) and cut>=144 and cut+289<=len(h)
            torch.testing.assert_close(context,full[:,max(0,cut-self.context_length):cut],rtol=0,atol=0,equal_nan=True)
            torch.testing.assert_close(target[:187],full[:187,cut:cut+289],rtol=0,atol=0,equal_nan=True)
            assert torch.isnan(target[187:]).all() and torch.isnan(cov[:187]).all()
            draws.append({'cut_weekday':cut,'maximum_target_original':cut+288+290,'context_last_original':cut-1+290})
            return result
    pipeline_module.Chronos2Dataset=AuxiliaryDataset;start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    try:
        with sdpa_kernel(SDPBackend.MATH):
            model=base.fit(items,prediction_length=289,finetune_mode='lora',lora_config=core.LORA,context_length=576,min_past=144,
                learning_rate=1e-5,num_steps=steps,batch_size=32,output_dir=folder/'trainer',callbacks=[core.Capture(folder,steps)],
                tf32=False,bf16=True,seed=1903,data_seed=1903,logging_steps=25 if steps>2 else 1,disable_tqdm=True,report_to='none',dataloader_num_workers=0,save_strategy='no')
    finally:pipeline_module.Chronos2Dataset=old
    adapter=folder/f'step_{steps}';assert draws and (adapter/'adapter_model.safetensors').exists()
    write(folder/'fit.json',{'steps':steps,'seed':1903,'target_count':187,'actual_group_size':189,'native_quantile_loss_only':True,
        'target30_observations_used_in_auxphase':False,'maximum_actual_label':max(r['maximum_target_original'] for r in draws),
        'draws':draws,'seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),
        'adapter_sha256':sha(adapter/'adapter_model.safetensors')})
    del model,base;free();return adapter
def export_base(adapter,dest):
    if dest.exists():raise FileExistsError(dest)
    model=load(adapter);plain=extract_model_from_parallel(model.model,keep_fp32_wrapper=False)
    if isinstance(plain,PeftModel):plain=plain.merge_and_unload()
    model.model=plain;model.model.eval();model.model.save_pretrained(dest,safe_serialization=True)
    restored=load(dest);a=model.model.state_dict();b=restored.model.state_dict()
    assert set(a)==set(b) and all(torch.equal(a[k],b[k]) for k in a)
    record={'auxiliary_adapter_sha256':sha(adapter/'adapter_model.safetensors'),'warmbase_sha256':sha(dest/'model.safetensors'),
        'all_state_tensors_bitwise_reloaded':True}
    del a,b,model,restored;free();return record
def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert sha(GENERAL/'model.safetensors')=='ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'
    assert sha(HERE/'lora_core34.py')==read(HERE/'CORE_REUSE.json')['source_sha256']
    sources={}
    for name,digest in read(HERE/'source_reference.json').items():
        p=Path(importlib.import_module(name).__file__);assert sha(p)==digest;sources[name]={'path':str(p),'sha256':digest}
    (HERE/'trained').mkdir(exist_ok=True)
    write(HERE/'trained/environment.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
        'sources':sources,'worker_sha256':sha(__file__),'target_core_sha256':sha(HERE/'lora_core34.py'),
        'no_new_public_data_or_task_sunday_access':True,'extra_auxiliary_training_budget_explicit':True})
    h,t,f,m=packet(861);aux=fit_aux(h,t,HERE/'smoke/auxiliary',2)
    export_base(aux,HERE/'smoke/warm_base');core.WEIGHTS=HERE/'smoke/warm_base'
    model,adapter=core.fit(h,t,30,m,HERE/'smoke/target',2);q0=core.forecast(model,h,t,f,30);del model;free()
    model=load(adapter);q1=core.forecast(model,h,t,f,30);del model;free();np.testing.assert_allclose(q0,q1,rtol=1e-5,atol=1)
    model=load(adapter);q2=core.forecast(model,h,t,f,30);del model;free();np.testing.assert_array_equal(q1,q2)
    np.savez_compressed(HERE/'smoke/replay_fields.npz',memory=q0,reload1=q1,reload2=q2)
    write(HERE/'smoke/SMOKE.json',{'status':'passed','aux_steps':2,'target_steps':2,'memory_vs_reload_max_abs':float(np.max(abs(q0-q1))),
        'two_reloads_bitwise':True,'externalFIT_labels_scored':False,'final_fresh_restart':True})
    for o in (861,1150):
        h,t,f,m=packet(o);aux=fit_aux(h,t,HERE/'models'/str(o)/'auxiliary',300)
        warm=HERE/'warm_base'/str(o);record=export_base(aux,warm);write(HERE/'trained'/f'{o}_WARM_BASE.json',record)
        core.WEIGHTS=warm;folder=HERE/'models'/str(o)/'target';model,adapter=core.fit(h,t,30,m,folder,300);del model;free()
        old=Path('/root/aie1903/roadmap_cell30_batch34_20261112/repair01/models')/str(o)/'target30'
        with np.load(old/'prepared.npz',allow_pickle=False) as a,np.load(folder/'prepared.npz',allow_pickle=False) as b:
            equal=all(np.array_equal(a[k],b[k],equal_nan=True) for k in a.files);assert equal
        same=read(old/'fit.json')['draws']==read(folder/'fit.json')['draws']
        model=load(adapter);q=core.forecast(model,h,t,f,30);del model;free()
        out=HERE/'trained'/f'{o}.npz';np.savez_compressed(out,raw_quantiles=q,levels=core.LEVELS,future_timestamps=f)
        write(out.with_suffix('.json'),{'origin':o,'target_steps':300,'auxiliary_steps':300,'seed':1903,'input_sha256':m['input_sha256'],
            'output_sha256':sha(out),'adapter_path':str(adapter.relative_to(HERE)),'adapter_sha256':sha(adapter/'adapter_model.safetensors'),
            'auxiliary_adapter_sha256':record['auxiliary_adapter_sha256'],'warmbase_sha256':record['warmbase_sha256'],
            'matched34_target_prepared_bitwise':equal,'matched34_target_draws_equal':same,
            'current_forecast_truth_used':False,'new_sunday_access':False})
        print('AUX_THEN_TARGET_COMPLETE',o,'target_draws_match34',same,flush=True)
    write(HERE/'TERMINAL.json',{'status':'complete','auxiliary300step_fits':2,'target300step_fits':2,
        'unscored_compound_smoke_fits':2,'official_submission':False})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
