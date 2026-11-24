"""Build conditional calibration features using existing public frozen backbones."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("DO_NOT_TRACK","1")
os.environ.setdefault("WANDB_MODE","disabled")

import argparse
import dataclasses
import importlib
import importlib.metadata
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from common import HERE,read,sha,write

LEVELS={"chronos":np.array([.01,*[i/20 for i in range(1,20)],.99]),
        "cisco":np.array([.01,.05,.1,.2,.25,.3,.4,.5,.6,.7,.75,.8,.9,.95,.99])}


def load_model(family,weights):
    if family=="chronos":
        from chronos import Chronos2Pipeline
        assert importlib.metadata.version("chronos-forecasting")=="2.3.2"
        assert importlib.metadata.version("transformers")=="4.57.6"
        model=Chronos2Pipeline.from_pretrained(str(weights),device_map="cuda",local_files_only=True,torch_dtype=torch.float32)
        model.model.eval()
        np.testing.assert_allclose(model.quantiles,LEVELS[family],atol=1e-12)
        return model
    from cisco_tsm import CiscoTsmMR,TimesFmHparams,TimesFmCheckpoint
    assert importlib.metadata.version("cisco-tsm")=="1.0.2" and importlib.metadata.version("timesfm")=="1.3.0"
    hp=TimesFmHparams(num_layers=25,num_heads=16,model_dims=1280,input_patch_len=32,output_patch_len=128,
        context_len=512,horizon_len=128,per_core_batch_size=8,use_positional_embedding=False,backend="gpu",
        quantiles=LEVELS[family].tolist())
    model=CiscoTsmMR(hparams=hp,checkpoint=TimesFmCheckpoint(path=str(weights/"torch_model.pt")),agg_factor=60)
    def finite(module,inputs,output):
        if not isinstance(output,torch.Tensor) or not torch.isfinite(output).all():
            raise FloatingPointError("Nonfinite Cisco backbone output before sanitization")
    model._model.register_forward_hook(finite)
    assert next(model._model.parameters()).dtype==torch.float32
    return model


def predict_chronos(model,history,times,future):
    dates=pd.to_datetime(times);fd=pd.to_datetime(future)
    phase=2*np.pi*np.asarray(dates.hour*60+dates.minute)/1440.
    fp=2*np.pi*np.asarray(fd.hour*60+fd.minute)/1440.
    frames=[];known=[]
    for i in range(history.shape[1]):
        frames.append(pd.DataFrame({"id":f"s{i}","timestamp":dates,"target":history[:,i].astype(np.float32),
            "sin_tod":np.sin(phase).astype(np.float32),"cos_tod":np.cos(phase).astype(np.float32)}))
        known.append(pd.DataFrame({"id":f"s{i}","timestamp":fd,"sin_tod":np.sin(fp).astype(np.float32),"cos_tod":np.cos(fp).astype(np.float32)}))
    result=model.predict_df(pd.concat(frames,ignore_index=True),future_df=pd.concat(known,ignore_index=True),
        prediction_length=289,quantile_levels=LEVELS["chronos"].tolist(),id_column="id",timestamp_column="timestamp",
        target="target",context_length=2048,batch_size=96,cross_learning=False)
    assert not result.duplicated(["id","timestamp"]).any() and set(result.target_name)=={"target"}
    ids=[f"s{i}" for i in range(history.shape[1])]
    def field(name):return result.pivot(index="timestamp",columns="id",values=name).reindex(index=fd,columns=ids).to_numpy(np.float32)
    raw=np.stack([field(str(float(q))) for q in LEVELS["chronos"]])
    return raw,field("predictions"),{}


def predict_cisco(model,history,times,future):
    contexts=[history[:,i].astype(np.float32) for i in range(history.shape[1])]
    coarse,fine=zip(*[model.build_multi_resolution(x,agg_factor=60) for x in contexts])
    predictions=model.forecast(contexts,horizon_len=289,batch_size=8,restrict_quantiles=False)
    raw=np.stack([np.stack([p["quantiles"][str(float(q))] for q in LEVELS["cisco"]]) for p in predictions],axis=-1)
    point=np.stack([p["mean"] for p in predictions],axis=-1)
    return raw,point,{"coarse_context":np.stack(coarse),"fine_context":np.stack(fine)}


def source_snapshot(family,output):
    names=(["chronos.chronos2.pipeline","chronos.chronos2.model","chronos.chronos2.dataset","chronos.chronos2.preprocess"] if family=="chronos" else
        ["cisco_tsm.cisco_tsm_mr","cisco_tsm.patched_decoder_multi_resolution","cisco_tsm.rope","cisco_tsm.constants",
         "timesfm.pytorch_patched_decoder","timesfm.timesfm_base","timesfm.timesfm_torch"])
    directory=output/"runtime_source";directory.mkdir(exist_ok=True)
    records={}
    for name in names:
        source=Path(importlib.import_module(name).__file__);snapshot=directory/(name.replace(".","_")+".py")
        shutil.copy2(source,snapshot);records[name]={"source":str(source),"snapshot":snapshot.name,"sha256":sha(source)}
    write(output/"source_identity.json",records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family",choices=("chronos","cisco"));parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--origins",type=int,nargs="+",default=[288,571,576,860]);args=parser.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    checkpoint=HERE/"checkpoints"/f"{args.family}.json"
    for item in read(checkpoint)["files"]:assert sha(args.weights/item["name"])==item["sha256"]
    output=HERE/f"bank_{args.family}";output.mkdir(exist_ok=True)
    model=load_model(args.family,args.weights);source_snapshot(args.family,output)
    packages={name:importlib.metadata.version(name) for name in sorted({d.metadata["Name"] for d in importlib.metadata.distributions() if d.metadata["Name"]})}
    write(output/"environment.json",{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
        "pandas":pd.__version__,"gpu":torch.cuda.get_device_name(0),"family":args.family,"resolved_packages":packages,
        "precision":"float32","model_config":dataclasses.asdict(model._model_config) if args.family=="cisco" else model.model.config.to_dict(),
        "worker_sha256":sha(Path(__file__)),"helper_sha256":sha(HERE/"common.py")})
    for n in args.origins:
        file=output/f"{n}.npz"
        if file.exists():raise FileExistsError(file)
        inp=HERE/"inputs"/f"{n}.npz";meta=read(inp.with_suffix(".json"))
        assert meta["input_sha256"]==sha(inp) and meta["plan_sha256"]==sha(HERE/"PLAN.json")
        assert meta["preparer_sha256"]==sha(HERE/"prepare.py") and meta["helper_sha256"]==sha(HERE/"common.py")
        assert meta["preflight_sha256"]==sha(HERE/"source_preflight.json") and meta["max_label_weekday"]==n-1
        assert meta["sunday_observations_parsed"]==0 and not meta["future_truth_present"]
        with np.load(inp,allow_pickle=False) as data:history,times,future=[data[k].copy() for k in ("history","timestamps","future_timestamps")]
        assert history.shape==(n,217) and times[-1]+300*10**9==future[0]
        tick=time.perf_counter();print(args.family,n,"START",history.shape,flush=True)
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
            raw,point,extra=(predict_chronos if args.family=="chronos" else predict_cisco)(model,history,times,future)
        assert raw.shape==(len(LEVELS[args.family]),289,217) and point.shape==(289,217)
        assert np.isfinite(raw).all() and np.isfinite(point).all()
        support=np.sort(np.maximum(raw,0.),axis=0)
        np.savez_compressed(file,raw_quantiles=raw,support=support,native_point=point,
            levels=LEVELS[args.family],future_timestamps=future,**extra)
        write(file.with_suffix(".json"),{"origin_weekday":n,"input_sha256":sha(inp),"forecast_sha256":sha(file),
            "worker_sha256":sha(Path(__file__)),"helper_sha256":sha(HERE/"common.py"),"plan_sha256":sha(HERE/"PLAN.json"),
            "checkpoint_sha256":sha(checkpoint),"max_label_weekday":n-1,"negative_quantiles":int((raw<0).sum()),
            "quantile_crossings":int((np.diff(raw,axis=0)<0).sum()),"seconds":time.perf_counter()-tick,"scored":False})
        print(args.family,n,"COMPLETE",round(time.perf_counter()-tick,2),flush=True)
    print("ALL_COMPLETE",args.family,flush=True)


if __name__=="__main__":main()
