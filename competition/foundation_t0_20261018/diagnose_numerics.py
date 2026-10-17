"""Read-only numerical diagnosis; no target scoring or search."""
import run_t0 as r
import numpy as np
import torch,json
from t0 import T0Forecaster
torch.set_num_threads(4);torch.manual_seed(42)
p,reg=r.guard();model=T0Forecaster.from_pretrained(str(r.ROOT/'checkpoint'),local_files_only=True,token=False).to('cuda').eval()
data=r.c.Data();cfg=p['configs'][1];x,cal=r.inputs(data.values,data.timestamps,720,cfg)
outs=[]
for i in range(4):
    out,stats=r.forward(model,x,cal,cfg,p);outs.append(out);print('REPEAT',i,stats,flush=True)
old=np.load(r.ROOT/'runs/forecasts'/cfg['name']/'720.npy',allow_pickle=False)
comp=[]
for i,out in enumerate(outs):
    for name,ref in [('saved_first',old),('fresh_first',outs[0])]:
        a=abs(out-ref);comp.append(dict(repeat=i,reference=name,changed=int((a!=0).sum()),max_absolute=float(a.max()),mean_absolute=float(a.mean()),max_relative=float((a/np.maximum(abs(ref),1)).max()),max_step289=float(a[:,:,-1].max()),noninteger_differences=int((a%1!=0).sum())))
torch.use_deterministic_algorithms(True)
with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
    det1,_=r.forward(model,x,cal,cfg,p);det2,_=r.forward(model,x,cal,cfg,p)
comp.append(dict(reference='math_deterministic_pair',changed=int((det1!=det2).sum()),max_absolute=float(abs(det1-det2).max())))
r.write(r.ROOT/'runs/numerical_diagnosis.json',dict(comparisons=comp,source_registration_sha256=r.c.sha(r.ROOT/'source_registration.json'),same_input_arrays=True,truth_or_metrics_read=False))
print(json.dumps(comp),flush=True)
