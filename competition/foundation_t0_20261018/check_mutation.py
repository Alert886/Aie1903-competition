"""Before scoring: check deterministic forward leaves inputs/parameters unchanged."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import run_t0 as r
import numpy as np,torch,hashlib
from t0 import T0Forecaster
torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.set_num_threads(4);torch.manual_seed(42)
p,reg=r.guard();model=T0Forecaster.from_pretrained(str(r.ROOT/'checkpoint'),local_files_only=True,token=False).to('cuda').eval()
def hashes(named):
    result={}
    for name,t in named:
        value=t.detach().cpu().contiguous().numpy();result[name]=dict(shape=list(value.shape),sha256=hashlib.sha256(value.tobytes()).hexdigest())
    return result
data=r.c.Data();cfg=p['configs'][1];x,cal=r.inputs(data.values,data.timestamps,720,cfg);x0=x.copy();cal0=cal.copy()
params0=hashes(model.named_parameters());buffers0=hashes(model.named_buffers())
with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
    first,_=r.forward(model,x,cal,cfg,p);params1=hashes(model.named_parameters());buffers1=hashes(model.named_buffers())
    second,_=r.forward(model,x,cal,cfg,p);params2=hashes(model.named_parameters());buffers2=hashes(model.named_buffers())
assert params0==params1==params2 and np.array_equal(x,x0) and np.array_equal(cal,cal0) and np.array_equal(first,second)
delta=lambda a,b:[name for name in sorted(set(a)|set(b)) if a.get(name)!=b.get(name)]
r.write(r.ROOT/'runs/mutation_diagnosis.json',dict(passed=True,parameters_unchanged=True,input_unchanged=True,calendar_unchanged=True,deterministic_max_error=float(abs(first-second).max()),buffer_changes_initial_to_first=delta(buffers0,buffers1),buffer_changes_first_to_second=delta(buffers1,buffers2),buffers0=buffers0,buffers1=buffers1,buffers2=buffers2,truth_or_metrics_read=False))
print('MUTATION_CHECK_PASS','first_buffer_changes',delta(buffers0,buffers1),'repeat_buffer_changes',delta(buffers1,buffers2),flush=True)
