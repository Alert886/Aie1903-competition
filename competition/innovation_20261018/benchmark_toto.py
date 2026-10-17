"""Marginal cost of the new Toto component, not full incumbent reconstruction cost."""
from pathlib import Path
import sys,time,json,importlib.util
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));import common as c
def main():
    import torch
    from toto2 import Toto2Model
    root=ROOT.parent/'foundation_toto_20261018'
    spec=importlib.util.spec_from_file_location('toto_pinned_run',root/'run_v2.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.guard()
    torch.manual_seed(42);torch.set_num_threads(4);d=c.Data();cfg=next(v for v in m.configurations() if v['name']=='raw_joint_c576')
    x,_=m.inputs(d.values,1728,cfg);target=torch.as_tensor(x[None],device='cuda');inputs=dict(target=target,target_mask=torch.ones_like(target,dtype=torch.bool),series_ids=torch.zeros(target.shape[:2],dtype=torch.long,device='cuda'))
    torch.cuda.synchronize();start=time.perf_counter();model=Toto2Model.from_pretrained(root/'checkpoint',local_files_only=True,token=False).to('cuda').eval();torch.cuda.synchronize();load_seconds=time.perf_counter()-start
    def forward():
        with torch.inference_mode():a=model.forecast(inputs,horizon=289,decode_block_size=None,has_missing_values=False)
        return a[4,0].float().cpu().numpy().T
    torch.cuda.synchronize();start=time.perf_counter();first=forward();torch.cuda.synchronize();cold_seconds=time.perf_counter()-start
    cached=np.load(root/'runs_v2/forecasts/raw_joint_c576/1728.npy')[:,4].T
    assert np.allclose(np.maximum(first,0),cached,rtol=1e-6,atol=1e-4)
    for _ in range(2):forward()
    torch.cuda.reset_peak_memory_stats();dur=[]
    for _ in range(20):
        torch.cuda.synchronize();t=time.perf_counter();p=forward();torch.cuda.synchronize();dur.append(time.perf_counter()-t)
    c.write_json(ROOT/'toto_marginal_benchmark.json',dict(origin=1728,shape=[289,217],repetitions=20,warmups=2,
        checkpoint_load_seconds=load_seconds,first_forward_seconds=cold_seconds,median_seconds=float(np.median(dur)),p95_seconds=float(np.percentile(dur,95)),
        times=dur,peak_allocated_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),torch=torch.__version__,
        parameters=sum(p.numel() for p in model.parameters()),weight_bytes=(root/'checkpoint/model.safetensors').stat().st_size,
        repeated_prediction_matches_cache=True,scope='Additional Toto joint c576 217x289 inference including output transfer; input resident. Does NOT include prior baseline model generation. Not total end-to-end hybrid timing.',
        pretrained_historical_training_cost='unknown',local_finetuning=False))
    print('BENCHMARK',np.median(dur),np.percentile(dur,95),flush=True)
if __name__=='__main__':main()
