"""Four fixed Chronos calls: prefix-only hindcast and independent aggregate forecast."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from chronos import Chronos2Pipeline

HERE = Path(__file__).resolve().parent
LEVELS = np.array([.01, *[i/20 for i in range(1,20)], .99])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),encoding="utf-8")


def nodes(raw):
    return np.c_[raw.sum(axis=1), raw]


def point_forecasts(support):
    masses = np.diff(np.r_[0., (LEVELS[:-1]+LEVELS[1:])/2, 1.])
    return support[10], np.tensordot(masses,support,axes=(0,0))


def predict(model, history, times, future):
    assert history.shape[0] == len(times) and len(future) == 289
    assert times[-1]+300*10**9 == future[0]
    y = nodes(history)
    dates, future_dates = pd.to_datetime(times), pd.to_datetime(future)
    phase = 2*np.pi*np.asarray(dates.hour*60+dates.minute)/1440.
    future_phase = 2*np.pi*np.asarray(future_dates.hour*60+future_dates.minute)/1440.
    context, known = [], []
    for i in range(31):
        context.append(pd.DataFrame({"id":f"n{i}","timestamp":dates,"target":y[:,i].astype(np.float32),
                                     "sin_tod":np.sin(phase).astype(np.float32),"cos_tod":np.cos(phase).astype(np.float32)}))
        known.append(pd.DataFrame({"id":f"n{i}","timestamp":future_dates,
                                   "sin_tod":np.sin(future_phase).astype(np.float32),"cos_tod":np.cos(future_phase).astype(np.float32)}))
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        result = model.predict_df(pd.concat(context,ignore_index=True), future_df=pd.concat(known,ignore_index=True),
            prediction_length=289, quantile_levels=LEVELS.tolist(), id_column="id", timestamp_column="timestamp",
            target="target", context_length=2048, batch_size=32, cross_learning=False)
    assert not result.duplicated(["id","timestamp"]).any()
    assert set(result["target_name"]) == {"target"}
    columns = [next(c for c in result.columns if c not in {"id","timestamp","target_name","predictions"} and
                    abs(float(c)-level)<1e-12) for level in LEVELS]
    raw = np.stack([result.pivot(index="timestamp",columns="id",values=c).reindex(
        index=future_dates,columns=[f"n{i}" for i in range(31)]).to_numpy(float) for c in columns])
    assert raw.shape == (21,289,31) and np.isfinite(raw).all()
    support = np.sort(np.maximum(raw,0.),axis=0)
    return raw,support


def run(model,origin):
    started = time.perf_counter()
    output = HERE/"trained"/f"{origin}.npz"
    if output.exists():
        raise FileExistsError(output)
    path = HERE/"inputs"/f"{origin}.npz"
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["input_sha256"] == sha(path)
    assert metadata["plan_sha256"] == sha(HERE/"PLAN.json")
    assert metadata["source_sha256"] == sha(HERE/"prepare.py")
    assert metadata["max_label_weekday"] == origin-291
    with np.load(path,allow_pickle=False) as data:
        history,times,future = [data[k].copy() for k in ("history","timestamps","future_timestamps")]
    assert history.shape == (origin-290,30) and np.isfinite(history).all() and (history>=0).all()
    cut = len(history)-289
    assert cut>0
    print(origin,"HINDCAST",cut,flush=True)
    calibration_raw,calibration = predict(model,history[:cut],times[:cut],times[cut:])
    print(origin,"MAIN",len(history),flush=True)
    raw,support = predict(model,history,times,future)
    cal_median,cal_mean = point_forecasts(calibration)
    median,mean = point_forecasts(support)
    np.savez_compressed(output,levels=LEVELS,hindcast_raw=calibration_raw,hindcast_support=calibration,
        future_raw=raw,future_support=support,hindcast_median=cal_median,hindcast_mean=cal_mean,
        future_median=median,future_mean=mean,future_timestamps=future,hindcast_timestamps=times[cut:])
    write(output.with_suffix(".json"),{"origin":origin,"input_sha256":sha(path),"forecast_sha256":sha(output),
        "script_sha256":sha(Path(__file__)),"plan_sha256":sha(HERE/"PLAN.json"),
        "checkpoint_sha256":sha(HERE/"checkpoint.json"),"max_label_weekday":metadata["max_label_weekday"],
        "hindcast_context_rows":cut,"main_context_rows":len(history),"scored":False,
        "main_nonnegative_projection_count":int((raw<0).sum()),
        "main_quantile_reorder_count":int((np.diff(raw,axis=0)<0).sum()),
        "seconds":time.perf_counter()-started})
    print(origin,"FINISHED",round(time.perf_counter()-started,2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origins",type=int,nargs="+",default=[861,1150])
    args = parser.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(4); torch.manual_seed(42); np.random.seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert importlib.metadata.version("chronos-forecasting")=="2.3.2"
    assert importlib.metadata.version("transformers")=="4.57.6"
    checkpoint=json.loads((HERE/"checkpoint.json").read_text())
    for item in checkpoint["files"]:
        assert sha(HERE/"weights"/item["name"])==item["sha256"]
    (HERE/"trained").mkdir(exist_ok=True)
    write(HERE/"trained/environment.json",{"python":platform.python_version(),"torch":torch.__version__,
        "numpy":np.__version__,"pandas":pd.__version__,"gpu":torch.cuda.get_device_name(0),
        "chronos":importlib.metadata.version("chronos-forecasting"),
        "transformers":importlib.metadata.version("transformers"),
        "modules":{"torch":torch.__file__,"pandas":pd.__file__,"numpy":np.__file__},
        "precision":"float32","script_sha256":sha(Path(__file__))})
    model=Chronos2Pipeline.from_pretrained(str(HERE/"weights"),device_map="cuda",local_files_only=True,torch_dtype=torch.float32)
    model.model.eval()
    np.testing.assert_allclose(model.quantiles,LEVELS,atol=1e-12)
    for origin in args.origins:
        run(model,origin)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    main()
