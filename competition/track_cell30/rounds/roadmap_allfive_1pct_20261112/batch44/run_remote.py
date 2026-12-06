import os
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('WANDB_MODE','disabled')
import importlib,platform,importlib.metadata
from pathlib import Path
import numpy as np
import torch
from chronos import Chronos2Pipeline
import frozen_core33 as core
HERE=Path(__file__).resolve().parent
core.HERE=HERE
sha=core.sha;read=core.read;write=core.write
def main():
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert sha(HERE/'frozen_core33.py')==read(HERE/'CORE_REUSE.json')['source_sha256']
    assert sha(core.WEIGHTS/'model.safetensors')=='ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'
    for name,digest in read(HERE/'source_reference.json').items():assert sha(importlib.import_module(name).__file__)==digest
    (HERE/'trained').mkdir(exist_ok=True)
    write(HERE/'trained/environment.json',{'python':platform.python_version(),'torch':torch.__version__,
        'chronos':importlib.metadata.version('chronos-forecasting'),'transformers':importlib.metadata.version('transformers'),
        'new_training':False,'new_packages':False,'source_core_sha256':sha(HERE/'frozen_core33.py')})
    model=Chronos2Pipeline.from_pretrained(str(core.WEIGHTS),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
    model.model.eval()
    for p in model.model.parameters():p.requires_grad_(False)
    for o in (861,1150):
        p=HERE/'inputs'/f'{o}.npz';m=read(p.with_suffix('.json'))
        assert sha(p)==m['input_sha256'] and sha(HERE/'PREDECLARED.json')==m['plan_sha256']
        assert m['no_new_sunday_access'] and not m['future_truth_present'] and m['max_observation_original']==o-1
        with np.load(p,allow_pickle=False) as z:h=z['history'].copy();t=z['timestamps'].copy();f=z['future_timestamps'].copy()
        assert h.shape==(o-290,303)
        core.infer(model,h,t,f,303,o)
        if o==861:
            with np.load(HERE/'trained/861_303.npz') as z:first=z['raw_quantiles'].copy()
            repeat=HERE/'repeat';(repeat/'trained').mkdir(parents=True);(repeat/'inputs').mkdir()
            (repeat/'inputs/861.npz').write_bytes(p.read_bytes());core.HERE=repeat
            try:core.infer(model,h,t,f,303,o)
            finally:core.HERE=HERE
            with np.load(repeat/'trained/861_303.npz') as z:np.testing.assert_array_equal(first,z['raw_quantiles'])
    assert all(not p.requires_grad and p.grad is None for p in model.model.parameters())
    write(HERE/'TERMINAL.json',{'status':'complete','new_training':False,'new_input_inferences':2,
        'unscored_bitwise_repeat':1,'official_submission':False})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
