"""Prefix-only forecast transfer; no target-window truth or raw CSV is opened."""

import hashlib
import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/"crossseries_forecast_risk_20261111"
sys.path.insert(0,str(PARENT))
spec=importlib.util.spec_from_file_location("peer_bank_reader",PARENT/"train_teachers.py")
bank_reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(bank_reader)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def fit_graph(history,arm):
    n,cells=history.shape
    assert cells==217 and arm in ("aux187","target29")
    mu=np.maximum(history.mean(axis=0),1.)
    z=history/mu-1.
    log=np.log1p(history);log-=log.mean(axis=0)
    norm=np.linalg.norm(log,axis=0);unit=log/np.maximum(norm,1e-12)
    correlation=unit.T@unit
    indices=[];weights=[];records=[]
    for target in range(30):
        pool=np.arange(30,217) if arm=="aux187" else np.array([j for j in range(30) if j!=target])
        selected=pool[np.lexsort((pool,-correlation[target,pool]))[:8]]
        assert len(set(selected.tolist()))==8 and target not in selected
        assert all(np.max(abs(history[:,target]-history[:,j]))>1. for j in selected)
        x=z[:,selected];y=z[:,target]
        def value(w):return np.mean((x@w-y)**2)+.1*np.sum(w**2)
        def gradient(w):return 2*x.T@(x@w-y)/n+.2*w
        result=minimize(value,np.zeros(8),jac=gradient,method="SLSQP",bounds=[(0.,1.)]*8,
            constraints={"type":"ineq","fun":lambda w:1.-w.sum(),"jac":lambda w:-np.ones(8)},
            options={"maxiter":100,"ftol":1e-10})
        assert result.success and result.x.min()>=-1e-10 and result.x.sum()<=1.+1e-10,result.message
        indices.append(selected);weights.append(result.x)
        records.append({"target":target,"status":str(result.message),"iterations":int(result.nit),
            "pearson":correlation[target,selected].tolist(),"sum_weights":float(result.x.sum()),
            "prefix_rows":n,"objective":float(value(result.x))})
    return np.stack(indices),np.stack(weights),mu,records


def transfer(q,point,indices,weights,mu):
    result=[];means=[]
    for target,(peers,w) in enumerate(zip(indices,weights)):
        result.append(mu[target]*(1.-w.sum()+np.einsum("qhk,k->qh",q[:,:,peers]/mu[peers],w)))
        means.append(mu[target]*(1.-w.sum()+(point[:,peers]/mu[peers])@w))
    support=np.stack(result,axis=-1);mean=np.stack(means,axis=-1)
    assert np.isfinite(support).all() and np.isfinite(mean).all()
    assert support.min()>=-1e-6 and np.diff(support,axis=0).min()>=-1e-6
    return np.maximum(support,0.),mean


def risk_heads(support,mean,levels):
    median=support[np.flatnonzero(levels==.5).item()]
    mass=np.diff(np.r_[0.,(levels[:-1]+levels[1:])/2,1.])[:,None,None]
    inverse=mass/np.maximum(support,1.)
    def wm(mask):
        weight=inverse*mask;total=weight.sum(axis=0)
        index=(weight.cumsum(axis=0)<.5*total).sum(axis=0).clip(0,len(levels)-1)
        selected=np.take_along_axis(support,index[None],axis=0)[0]
        return np.where(total>1e-12,selected,median)
    result=np.stack([median,np.maximum(mean,0.),wm(support>0),wm(support>=3e5),wm(support>=1e6)])
    assert result.shape==(5,289,30) and np.isfinite(result).all() and (result>=0).all()
    return result


def build(n,arm):
    assert n in (571,860),"Only FIT prefixes in this phase"
    output=HERE/"trained";output.mkdir(exist_ok=True)
    graph=output/f"{n}_{arm}_graph.npz"
    if graph.exists():raise FileExistsError(graph)
    packed=bank_reader.prefix(n)
    indices,weights,mu,records=fit_graph(packed["history"],arm)
    np.savez_compressed(graph,indices=indices,weights=weights,mu=mu)
    write(graph.with_suffix(".json"),{"n":n,"arm":arm,"input_sha256":sha(PARENT/"inputs"/f"{n}.npz"),
        "graph_sha256":sha(graph),"worker_sha256":sha(Path(__file__)),"plan_sha256":sha(HERE/"PLAN.json"),
        "max_observation_weekday":n-1,"sunday_used":False,"peer_count":8,"records":records})
    for family in ("chronos","cisco"):
        path=output/f"{n}_{arm}_{family}.npz"
        if path.exists():raise FileExistsError(path)
        q,_,levels=bank_reader.bank(family,n)
        bank=PARENT/f"bank_{family}"/f"{n}.npz"
        with np.load(bank,allow_pickle=False) as data:point=data["native_point"].copy()
        support,mean=transfer(q,point,indices,weights,mu)
        np.savez_compressed(path,cell30=risk_heads(support,mean,levels),support=support,native_point=mean,
            levels=levels,future_timestamps=packed["future_timestamps"])
        write(path.with_suffix(".json"),{"n":n,"arm":arm,"family":family,
            "forecast_sha256":sha(path),"worker_sha256":sha(Path(__file__)),"plan_sha256":sha(HERE/"PLAN.json"),
            "input_sha256":sha(PARENT/"inputs"/f"{n}.npz"),"source_bank_sha256":sha(bank),
            "graph_sha256":sha(graph),"max_observation_weekday":n-1,"sunday_used":False,
            "negative_transferred_point_count":int((mean<0).sum()),"future_truth_present":False})
    print(n,arm,"GRAPH_AND_TWO_FAMILIES_COMPLETE",flush=True)


@lru_cache(maxsize=None)
def teacher(origin,arm):
    assert origin in (861,1150),"No late teacher read in FIT phase"
    n=origin-290;forecasts=[]
    for family in ("chronos","cisco"):
        path=HERE/"trained"/f"{n}_{arm}_{family}.npz";meta=read(path.with_suffix(".json"))
        for key,source in {"forecast_sha256":path,"worker_sha256":Path(__file__),"plan_sha256":HERE/"PLAN.json",
            "input_sha256":PARENT/"inputs"/f"{n}.npz","source_bank_sha256":PARENT/f"bank_{family}"/f"{n}.npz",
            "graph_sha256":HERE/"trained"/f"{n}_{arm}_graph.npz"}.items():assert meta[key]==sha(source)
        assert meta["max_observation_weekday"]==n-1 and not meta["sunday_used"] and not meta["future_truth_present"]
        with np.load(path,allow_pickle=False) as data:forecast=data["cell30"].copy()
        assert forecast.shape==(5,289,30) and np.isfinite(forecast).all() and (forecast>=0).all()
        forecasts.append(forecast)
    return forecasts


if __name__=="__main__":
    for n in (571,860):
        for arm in ("aux187","target29"):build(n,arm)
    print("PEER_TRANSFER_COMPLETE",flush=True)
