"""Fixed public CiscoCTSM1.0 native multiresolution inference on visible prefixes."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("DO_NOT_TRACK","1")

import argparse
import dataclasses
import hashlib
import importlib
import importlib.metadata
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from cisco_tsm import CiscoTsmMR,TimesFmHparams,TimesFmCheckpoint

HERE=Path(__file__).resolve().parent
HEADS=("MAE","RMSE","MAPE","MAPE_ge_300000","MAPE_ge_1000000")
LEVELS=np.array([.01,.05,.1,.2,.25,.3,.4,.5,.6,.7,.75,.8,.9,.95,.99])


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding="utf-8"))
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def weighted_median(support,weight,fallback):
    total=weight.sum(axis=0)
    index=(weight.cumsum(axis=0)<.5*total).sum(axis=0).clip(0,len(support)-1)
    selected=np.take_along_axis(support,index[None],axis=0)[0]
    return np.where(total>1e-12,selected,fallback)


def heads(support,mean):
    assert np.all(np.diff(support,axis=0)>=0)
    median=support[np.flatnonzero(LEVELS==.5).item()]
    mass=np.diff(np.r_[0.,(LEVELS[:-1]+LEVELS[1:])/2,1.])[:,None,None]
    inverse=mass/np.maximum(support,1.)
    percentages=[weighted_median(support,inverse*mask,median) for mask in
        (support>0,support>=3e5,support>=1e6)]
    result=np.stack([median,np.maximum(mean,0.),*percentages])
    assert np.isfinite(result).all() and (result>=0).all()
    return result


def snapshot_sources():
    output=HERE/"runtime_source"
    output.mkdir(exist_ok=True)
    records={}
    for name in ["cisco_tsm.cisco_tsm_mr","cisco_tsm.patched_decoder_multi_resolution",
                 "cisco_tsm.rope","cisco_tsm.constants","timesfm.pytorch_patched_decoder",
                 "timesfm.timesfm_base","timesfm.timesfm_torch"]:
        source=Path(importlib.import_module(name).__file__)
        destination=output/(name.replace(".","_")+".py")
        shutil.copy2(source,destination)
        records[name]={"source":str(source),"sha256":sha(source),"snapshot":destination.name}
    write(HERE/"trained/source_identity.json",records)


def run(model,origin):
    started=time.perf_counter()
    path=HERE/"inputs"/f"{origin}.npz"
    output=HERE/"trained"/f"{origin}.npz"
    if output.exists():raise FileExistsError(output)
    metadata=read(path.with_suffix(".json"))
    assert metadata["input_sha256"]==sha(path)
    assert metadata["plan_sha256"]==sha(HERE/"PLAN.json")
    assert metadata["source_sha256"]==sha(HERE/"prepare.py")
    assert not metadata["sunday_used"] and not metadata["future_truth_present"]
    assert metadata["max_label_weekday"]<origin-290
    with np.load(path,allow_pickle=False) as file:
        history=file["history"].copy()
        times=file["timestamps"].copy()
        future=file["future_timestamps"].copy()
    assert history.shape==(origin-290,30) and np.isfinite(history).all() and (history>=0).all()
    assert len(future)==289 and times[-1]+300*10**9==future[0]
    contexts=[history[:,i].astype(np.float32) for i in range(30)]
    coarse,fine=zip(*[model.build_multi_resolution(x,agg_factor=60) for x in contexts])
    coarse=np.stack(coarse);fine=np.stack(fine)
    assert coarse.shape==(30,len(history)//60) and fine.shape==(30,512)
    print(origin,"NATIVE_CISCO",len(history),"COARSE",coarse.shape[-1],"HORIZON",289,flush=True)
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
        forecasts=model.forecast(contexts,horizon_len=289,batch_size=8,restrict_quantiles=False)
    assert len(forecasts)==30
    raw=np.stack([np.stack([f["quantiles"][str(float(q))] for q in LEVELS]) for f in forecasts],axis=-1)
    mean=np.stack([f["mean"] for f in forecasts],axis=-1)
    assert raw.shape==(15,289,30) and mean.shape==(289,30)
    assert np.isfinite(raw).all() and np.isfinite(mean).all()
    support=np.sort(np.maximum(raw,0.),axis=0)
    prediction=heads(support,mean)
    np.savez_compressed(output,cell30=prediction,raw_quantiles=raw,support=support,native_mean=mean,
        levels=LEVELS,coarse_context=coarse,fine_context=fine,future_timestamps=future)
    write(output.with_suffix(".json"),{"origin":origin,"heads":HEADS,"input_sha256":sha(path),
        "forecast_sha256":sha(output),"script_sha256":sha(Path(__file__)),"plan_sha256":sha(HERE/"PLAN.json"),
        "checkpoint_sha256":sha(HERE/"checkpoint.json"),"max_label_weekday":metadata["max_label_weekday"],
        "independent_teachers":1,"context_rows":len(history),"coarse_rows":coarse.shape[-1],
        "fine_rows":fine.shape[-1],"autoregressive_chunks":3,
        "nonnegative_quantile_projection_count":int((raw<0).sum()),
        "quantile_reorder_count":int((np.diff(raw,axis=0)<0).sum()),
        "negative_native_mean_count":int((mean<0).sum()),"scored":False,"seconds":time.perf_counter()-started})
    print(origin,"FINISHED",round(time.perf_counter()-started,2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origins",type=int,nargs="+",default=[861,1150])
    args=parser.parse_args()
    assert torch.cuda.is_available()
    assert importlib.metadata.version("cisco-tsm")=="1.0.2"
    assert importlib.metadata.version("timesfm")=="1.3.0"
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    checkpoint=read(HERE/"checkpoint.json")
    for item in checkpoint["files"]:assert sha(HERE/"weights"/item["name"])==item["sha256"]
    (HERE/"trained").mkdir(exist_ok=True)
    snapshot_sources()
    hparams=TimesFmHparams(num_layers=25,num_heads=16,model_dims=1280,input_patch_len=32,output_patch_len=128,
        context_len=512,horizon_len=128,per_core_batch_size=8,use_positional_embedding=False,
        backend="gpu",quantiles=LEVELS.tolist())
    model=CiscoTsmMR(hparams=hparams,checkpoint=TimesFmCheckpoint(path=str(HERE/"weights/torch_model.pt")),agg_factor=60)
    def finite_output(module,inputs,output):
        if not isinstance(output,torch.Tensor) or not torch.isfinite(output).all():
            raise FloatingPointError("Nonfinite backbone output before upstream sanitization")
    model._model.register_forward_hook(finite_output)
    assert next(model._model.parameters()).dtype==torch.float32
    write(HERE/"trained/environment.json",{"python":platform.python_version(),"torch":torch.__version__,
        "numpy":np.__version__,"cisco_tsm":importlib.metadata.version("cisco-tsm"),
        "timesfm":importlib.metadata.version("timesfm"),"gpu":torch.cuda.get_device_name(0),
        "resolved_packages":{name:importlib.metadata.version(name) for name in sorted(
            {d.metadata["Name"] for d in importlib.metadata.distributions() if d.metadata["Name"]})},
        "precision":"float32","config":dataclasses.asdict(model._model_config),
        "script_sha256":sha(Path(__file__))})
    for origin in args.origins:run(model,origin)
    print("COMPLETE",flush=True)


if __name__=="__main__":main()
