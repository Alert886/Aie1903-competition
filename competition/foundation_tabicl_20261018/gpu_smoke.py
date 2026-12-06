"""Unscored synthetic CUDA check using the unchanged registered estimator."""
from pathlib import Path
import sys,time,json,subprocess,platform
sys.dont_write_bytecode=True
import run_tabicl as r
import numpy as np
import pandas as pd
import torch

def main():
    p=r.guard(True);r.settings();assert torch.cuda.is_available()
    rng=np.random.default_rng(42);t=np.arange(1009)
    values=(1e6+2e5*np.sin(2*np.pi*t/288)+rng.normal(0,1e4,len(t)))[:,None]
    stamps=pd.date_range('2024-11-30 23:00',periods=len(t),freq='5min');rows=[]
    for cfg in p['inputs']:
        parts=r.table(values,stamps,720,0,cfg)
        changed=values.copy();changed[720:]=1e12
        other=r.table(changed,stamps,720,0,cfg)
        assert r.feature_hash(parts)==r.feature_hash(other)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        first=r.estimate(*parts[:3],'tabicl','cuda');torch.cuda.synchronize();seconds=time.perf_counter()-start
        repeated=r.estimate(*other[:3],'tabicl','cuda');torch.cuda.synchronize()
        assert np.array_equal(first,repeated),(cfg['name'],float(abs(first-repeated).max()))
        point=r.inverse(first,cfg['transform']);assert point.shape==(289,) and np.isfinite(point).all() and (point>=0).all()
        rows.append(dict(config=cfg['name'],shape=list(point.shape),seconds=seconds,peak_bytes=torch.cuda.max_memory_allocated(),input_sha256=r.feature_hash(parts),repeat_reload_max_abs=0,step289_max_abs=0))
        print('GPU_SMOKE',rows[-1],flush=True)
    out=r.ROOT/'runs/gpu_smoke.json';assert not out.exists()
    r.write(out,dict(passed=True,synthetic_only=True,no_competition_score_read=True,device=torch.cuda.get_device_name(0),torch=torch.__version__,python=platform.python_version(),rows=rows,protocol_sha256=r.c.sha(r.ROOT/'protocol.json'),source_registration_sha256=r.c.sha(r.ROOT/'source_registration.json'),smoke_source_sha256=r.c.sha(Path(__file__)),gpu_inventory=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip()))

if __name__=='__main__':main()
