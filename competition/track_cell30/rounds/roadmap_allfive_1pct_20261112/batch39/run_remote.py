import os
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json,importlib,importlib.metadata,platform
from pathlib import Path
import numpy as np
import torch
from accelerate.utils import extract_model_from_parallel
from peft import PeftModel
from chronos import Chronos2Pipeline
import lora_core34 as core
HERE=Path(__file__).resolve().parent
sha=core.sha;read=core.read;write=core.write;free=core.free
def load(p):return Chronos2Pipeline.from_pretrained(str(p),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
def packet(o):
    p=HERE/'inputs'/f'{o}.npz';meta=read(p.with_suffix('.json'))
    assert sha(p)==meta['input_sha256'] and sha(HERE/'PREDECLARED.json')==meta['plan_sha256']
    assert not meta['current_forecast_truth_present'] and meta['no_new_sunday_access'] and meta['max_observation_original']==o-1
    with np.load(p,allow_pickle=False) as f:return f['history'].copy(),f['timestamps'].copy(),f['future_timestamps'].copy(),meta
def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert importlib.metadata.version('peft')=='0.21.2' and importlib.metadata.version('chronos-forecasting')=='2.3.2'
    assert sha(HERE/'lora_core34.py')==read(HERE/'CORE_REUSE.json')['source_sha256']
    sources={}
    for name,digest in read(HERE/'source_reference.json').items():
        p=Path(importlib.import_module(name).__file__);assert sha(p)==digest;sources[name]={'path':str(p),'sha256':digest}
    (HERE/'trained').mkdir(exist_ok=True);parent=read(HERE/'PUBLIC_PARENT.json');source=Path(parent['remote_adapter'])
    assert sha(source/'adapter_model.safetensors')==parent['adapter_sha256']
    model=load(source);canonical=extract_model_from_parallel(model.model,keep_fp32_wrapper=False)
    if isinstance(canonical,PeftModel):canonical=canonical.merge_and_unload()
    model.model=canonical;model.model.eval();dest=HERE/'domain_base'
    if dest.exists():raise FileExistsError(dest)
    model.model.save_pretrained(dest,safe_serialization=True)
    restored=load(dest);a=model.model.state_dict();b=restored.model.state_dict()
    assert set(a)==set(b) and all(torch.equal(a[k],b[k]) for k in a)
    write(HERE/'trained/DOMAIN_BASE.json',{'parent_adapter_sha256':parent['adapter_sha256'],'derived_model_sha256':sha(dest/'model.safetensors'),
        'derived_config_sha256':sha(dest/'config.json'),'all_state_tensors_bitwise_reloaded':True,
        'public_training_repeated':False,'new_private_training_started':False})
    del a,b,model,restored;free()
    core.WEIGHTS=dest
    write(HERE/'trained/environment.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
        'sources':sources,'worker_sha256':sha(__file__),'core34_sha256':sha(HERE/'lora_core34.py'),
        'base_model_changed_only_by_fixed_public38_adapter':True,'public_raw_data_accessed_by_this_run':False})
    h,t,f,meta=packet(861);model,adapter=core.fit(h,t,30,meta,HERE/'smoke',2)
    q0=core.forecast(model,h,t,f,30);del model;free()
    model=load(adapter);q1=core.forecast(model,h,t,f,30);del model;free()
    np.testing.assert_allclose(q0,q1,rtol=1e-5,atol=1)
    model=load(adapter);q2=core.forecast(model,h,t,f,30);del model;free();np.testing.assert_array_equal(q1,q2)
    np.savez_compressed(HERE/'smoke/replay_fields.npz',memory=q0,reload1=q1,reload2=q2)
    write(HERE/'smoke/SMOKE.json',{'status':'passed','memory_vs_reload_max_abs':float(np.max(abs(q0-q1))),
        'two_reloads_bitwise':True,'correct_PEFT_domain_base_path':str(dest),'externalFIT_labels_scored':False,'final_fresh_restart':True})
    for o in (861,1150):
        h,t,f,meta=packet(o);folder=HERE/'models'/str(o)
        model,adapter=core.fit(h,t,30,meta,folder,300);del model;free()
        old=Path('/root/aie1903/roadmap_cell30_batch34_20261112/repair01/models')/str(o)/'target30'
        with np.load(old/'prepared.npz',allow_pickle=False) as a,np.load(folder/'prepared.npz',allow_pickle=False) as b:
            equal=all(np.array_equal(a[k],b[k],equal_nan=True) for k in a.files);assert equal
        oldfit=read(old/'fit.json');newfit=read(folder/'fit.json');drawsame=oldfit['draws']==newfit['draws']
        model=load(adapter);q=core.forecast(model,h,t,f,30);del model;free()
        out=HERE/'trained'/f'{o}.npz';np.savez_compressed(out,raw_quantiles=q,levels=core.LEVELS,future_timestamps=f)
        write(out.with_suffix('.json'),{'origin':o,'steps':300,'seed':1903,'input_sha256':meta['input_sha256'],
            'output_sha256':sha(out),'adapter_path':str(adapter.relative_to(HERE)),'adapter_sha256':sha(adapter/'adapter_model.safetensors'),
            'initialization_parent_adapter_sha256':parent['adapter_sha256'],'matched34_prepared_bitwise':equal,'matched34_cut_draws_equal':drawsame,
            'only_new_LoRA_trained':True,'current_forecast_truth_used':False,'new_sunday_access':False})
        print('SEQUENTIAL_DOMAIN_COMPLETE',o,'draws_match34',drawsame,flush=True)
    write(HERE/'TERMINAL.json',{'status':'complete','new_local300step_fits':2,'unscored2step_smoke':1,
        'public_training_repeated':False,'official_submission':False})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
