"""Matched exact-risk calibration: target-only versus217distinct-series training."""

import argparse
import platform
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np

from common import HERE,read,sha,write

ANCHORS=(288,576,864)
HEADS=("MAE","MSE","MAPE","MAPE_ge_300000","MAPE_ge_1000000")


@lru_cache(maxsize=None)
def prefix(n):
    path=HERE/"inputs"/f"{n}.npz";meta=read(path.with_suffix(".json"))
    assert meta["input_sha256"]==sha(path) and meta["max_label_weekday"]==n-1
    assert meta["preparer_sha256"]==sha(HERE/"prepare.py") and meta["plan_sha256"]==sha(HERE/"PLAN.json")
    assert meta["sunday_observations_parsed"]==0 and not meta["future_truth_present"]
    with np.load(path,allow_pickle=False) as data:
        result={k:data[k].copy() for k in ("history","timestamps","future_timestamps","columns")}
    assert result["history"].shape==(n,217)
    return result


def bank(family,n):
    path=HERE/f"bank_{family}"/f"{n}.npz";meta=read(path.with_suffix(".json"))
    assert meta["forecast_sha256"]==sha(path) and meta["input_sha256"]==sha(HERE/"inputs"/f"{n}.npz")
    assert meta["worker_sha256"]==sha(HERE/"run_bank.py") and meta["helper_sha256"]==sha(HERE/"common.py")
    assert meta["plan_sha256"]==sha(HERE/"PLAN.json") and meta["checkpoint_sha256"]==sha(HERE/"checkpoints"/f"{family}.json")
    assert meta["max_label_weekday"]==n-1
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["future_timestamps"],prefix(n)["future_timestamps"])
        q=data["support"].astype(float);point=data["native_point"].astype(float);levels=data["levels"].copy()
    assert q.shape==(len(levels),289,217) and np.isfinite(q).all() and (q>=0).all()
    assert np.all(np.diff(q,axis=0)>=0) and np.isfinite(point).all()
    return q,np.maximum(point,0.),levels


@lru_cache(maxsize=None)
def snapshot(n):
    packed=prefix(n);history=packed["history"]
    scale=np.maximum(history.mean(axis=0),2e4)
    c,cp,cl=bank("chronos",n);s,sp,sl=bank("cisco",n)
    cm=c[np.flatnonzero(cl==.5).item()];sm=s[np.flatnonzero(sl==.5).item()]
    reference=np.maximum((cm+sm)/2,1.)
    phase=np.arange(n)%288;future_phase=(n+np.arange(289))%288
    minutes=(packed["future_timestamps"]//(60*10**9))%1440
    np.testing.assert_array_equal(minutes,future_phase*5)
    profile=np.empty((288,217,7),dtype=float)
    for slot in range(288):
        values=history[phase==slot]
        assert len(values)>0
        profile[slot]=np.stack([values.mean(0)/scale,np.median(values,axis=0)/scale,
            values.std(0)/scale,(values>0).mean(0),(values>=3e5).mean(0),(values>=1e6).mean(0),
            np.full(217,np.log1p(len(values)))],axis=-1)
    expand=lambda z:np.broadcast_to(z,(289,217))
    phi=2*np.pi*future_phase[:,None]/288.
    fields=[expand(np.log1p(scale)),expand(history.std(0)/scale),expand(history[-288:].mean(0)/scale),
        *[profile[future_phase,:,i] for i in range(7)],
        *[expand(fn(k*phi)) for k in (1,2,3) for fn in (np.sin,np.cos)],
        expand(np.arange(289)[:,None]/288.),expand((np.arange(289)//128)[:,None]/2.)]
    qfeatures=np.concatenate([c,s],axis=0).transpose(1,2,0)/scale[None,:,None]
    points=np.stack([cp/scale,sp/scale],axis=-1)
    x=np.concatenate([qfeatures,points,np.stack(fields,axis=-1)],axis=-1).astype(np.float32)
    assert x.shape==(289,217,56) and np.isfinite(x).all()
    return x,reference,np.broadcast_to(scale,reference.shape).copy()


def training_data(n,arm):
    history=prefix(n)["history"]
    count=217 if arm=="pooled217" else 30
    pieces=[];used=[]
    for j in ANCHORS:
        if j>=n:continue
        np.testing.assert_array_equal(prefix(j)["history"],history[:j])
        take=min(288,n-j)
        x,ref,scale=snapshot(j)
        pieces.append((x[:take,:count].reshape(-1,56),ref[:take,:count].ravel(),
            scale[:take,:count].ravel(),history[j:j+take,:count].ravel()))
        used.append({"anchor":j,"label_first":j,"label_last":j+take-1,"series":count})
    arrays=[np.concatenate(p) for p in zip(*pieces)]
    assert len(arrays[-1])==(n-288)*count and np.isfinite(arrays[0]).all()
    return (*arrays,used)


def late_guard(n):
    if n in (571,860):return
    assert n==1149
    import study
    lock=read(HERE/"selection.json");assert lock["identity"]==study.identity()
    *_,fit_ok,control_ok=study.fit_reports(lock)
    assert fit_ok and control_ok,"Refuse newdiagnostic teacher beforeFIT qualification"


def train(n,arm):
    late_guard(n)
    x,ref,scale,y,used=training_data(n,arm)
    future,future_ref,future_scale=snapshot(n)
    future=future[:,:30].reshape(-1,56);future_ref=future_ref[:,:30];future_scale=future_scale[:,:30]
    target=(y-ref)/scale
    output=HERE/"trained";output.mkdir(exist_ok=True);(output/"models").mkdir(exist_ok=True)
    for seed in (1903,42):
        path=output/f"{n}_{arm}_s{seed}.npz"
        if path.exists():raise FileExistsError(path)
        heads=[];records=[]
        for h in range(5):
            if h<2:
                active=np.ones(len(y),dtype=bool);weight=scale**(2 if h==1 else 1)
            else:
                threshold=(0.,3e5,1e6)[h-2]
                active=y>0 if h==2 else y>=threshold
                weight=scale/np.maximum(y,1.)
            assert active.sum()>=400
            w=weight[active];w=w/w.mean()
            dataset=lgb.Dataset(x[active],label=target[active],weight=w)
            params={"objective":"regression" if h==1 else "regression_l1","num_leaves":7,"max_depth":3,
                "min_data_in_leaf":200,"learning_rate":.04,"lambda_l2":20.,"max_bin":63,
                "feature_fraction":.9,"bagging_fraction":.85,"bagging_freq":1,"seed":seed,
                "feature_fraction_seed":seed,"bagging_seed":seed,"data_random_seed":seed,
                "num_threads":4,"deterministic":True,"force_col_wise":True,"verbosity":-1}
            model=lgb.train(params,dataset,num_boost_round=90)
            prediction=future_ref+future_scale*model.predict(future).reshape(289,30)
            assert np.isfinite(prediction).all()
            heads.append(prediction)
            model_path=output/"models"/f"{n}_{arm}_s{seed}_h{h}.txt"
            model_path.write_text(model.model_to_string(),encoding="utf-8",newline="\n")
            records.append({"head":HEADS[h],"active_rows":int(active.sum()),"actual_trees":model.num_trees(),
                "model_file":model_path.name,"model_sha256":sha(model_path),"params":params})
        raw=np.stack(heads);prediction=np.maximum(raw,0.)
        np.savez_compressed(path,cell30=prediction,raw_cell30=raw)
        write(path.with_suffix(".json"),{"origin_weekday":n,"arm":arm,"seed":seed,"heads":HEADS,
            "train_rows":len(y),"max_training_label_weekday":n-1,"training_blocks":used,
            "input_sha256":sha(HERE/"inputs"/f"{n}.npz"),"forecast_sha256":sha(path),
            "trainer_sha256":sha(Path(__file__)),"helper_sha256":sha(HERE/"common.py"),"plan_sha256":sha(HERE/"PLAN.json"),
            "bank_sources":{f"{j}_{family}":sha(HERE/f"bank_{family}"/f"{j}.npz") for j in [*[u["anchor"] for u in used],n] for family in ("chronos","cisco")},
            "negative_output_projection_count":int((raw<0).sum()),"sunday_used":False,"models":records})
        print(n,arm,seed,"TRAINED",len(y),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origins",type=int,nargs="+",default=[571,860]);parser.add_argument("--arms",nargs="+",choices=("pooled217","target30"),default=["pooled217","target30"])
    args=parser.parse_args();(HERE/"trained").mkdir(exist_ok=True)
    write(HERE/"trained/environment.json",{"python":platform.python_version(),"lightgbm":lgb.__version__,"numpy":np.__version__,
        "trainer_sha256":sha(Path(__file__)),"helper_sha256":sha(HERE/"common.py"),"plan_sha256":sha(HERE/"PLAN.json"),"new_independent_dates":0})
    for origin in args.origins:
        for arm in args.arms:train(origin,arm)
    print("TEACHERS_COMPLETE",flush=True)
