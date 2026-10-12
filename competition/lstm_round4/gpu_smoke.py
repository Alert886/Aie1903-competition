import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import torch,numpy as np
from dataclasses import replace
from research.common import Data,PREVIOUS,BUDGET,Budget,write_json,seed_all
from research.model import Config,Forecaster,loss_fn
from research.data import Bank
from research.train import infer
torch.set_num_threads(4)
seed_all(42)
data=Data(); records=[]
with Budget(BUDGET,'verify'):
    saved=torch.load(PREVIOUS/'runs/main/final_models/1728/0/best.pt',weights_only=True)
    cfg=Config(**saved['config'])
    model=Forecaster(cfg).cuda(); model.load_state_dict(saved['state_dict']); model.eval()
    bank=Bank(data,1728,cfg,'cuda',saved['scaler'],True)
    actual=infer(model,bank)
    expected=np.load(PREVIOUS/'runs/main/final_models/1728/0/prediction.npy')
    np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1)
    records.append({'check':'legacy_checkpoint_forward_compatibility','max_abs_error':float(np.max(np.abs(actual-expected)))})
    del model,bank
    for transform,precision in [('log1p','fp32'),('sqrt','fp32'),('asinh','fp32'),('asinh','bf16')]:
        seed_all(42)
        cfg=Config(name='smoke',lookback=144,early_windows=True,transform=transform,seasonal=False,loss='pinball',partial_targets=True,seasonal_context=True,metric_weight=.25,precision=precision)
        bank=Bank(data,720,cfg,'cuda')
        model=Forecaster(cfg).cuda(); opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr)
        b=bank.batch(torch.cat([torch.arange(128,device='cuda'),torch.arange(bank.size-128,bank.size,device='cuda')]))
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
            pred=model(b)
        loss=loss_fn(pred.float(),b,cfg,bank.scales)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True); opt.step()
        torch.cuda.synchronize()
        records.append({'transform':transform,'precision':precision,'loss':float(loss.detach()),'samples':bank.size,'known_labels':int(b['mask'].sum())})
        del model,bank,opt
        torch.cuda.empty_cache()
write_json(Path('runs/verification/gpu_smoke.json'),records)
print('GPU_SMOKE_AND_COMPATIBILITY_PASS',records,flush=True)
