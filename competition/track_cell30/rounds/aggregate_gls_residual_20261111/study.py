"""Freeze proxy-covariance total reconciliation and its diagonal matched control."""

import argparse
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
SHARED=HERE.parent/"boosted_residual_20261111"
sys.path.insert(0,str(SHARED))
spec=importlib.util.spec_from_file_location("previous_bounded_risk",SHARED/"study.py")
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
core=previous.core


@lru_cache(maxsize=None)
def teacher(origin,diagonal=False):
    path=HERE/"trained"/f"{origin}.npz"
    meta=core.read(path.with_suffix(".json"))
    assert meta["input_sha256"]==core.sha(HERE/"inputs"/f"{origin}.npz")
    assert meta["forecast_sha256"]==core.sha(path)
    assert meta["script_sha256"]==core.sha(HERE/"run_aggregate.py")
    assert meta["plan_sha256"]==core.sha(HERE/"PLAN.json")
    assert meta["checkpoint_sha256"]==core.sha(HERE/"checkpoint.json")
    assert meta["max_label_weekday"]<origin-290
    with np.load(HERE/"inputs"/f"{origin}.npz",allow_pickle=False) as data:
        raw=data["history"].copy()
        dates=data["timestamps"].copy()
        future=data["future_timestamps"].copy()
    truth=np.c_[raw[-289:].sum(axis=1),raw[-289:]]
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["hindcast_timestamps"],dates[-289:])
        np.testing.assert_array_equal(data["future_timestamps"],future)
        points={k:data[k].copy() for k in ("hindcast_median","hindcast_mean","future_median","future_mean")}
    assert all(v.shape==(289,31) and np.isfinite(v).all() for v in points.values())
    constraint=np.r_[1.,-np.ones(30)]
    allocations=[]
    totals=[]
    for kind in ("median","mean"):
        errors=points["hindcast_"+kind]-truth
        covariance=np.cov(errors,rowvar=False,ddof=1)
        diag=np.diag(np.diag(covariance))
        matrix=diag.copy() if diagonal else .5*covariance+.5*diag
        matrix+=np.eye(31)*(1e-8*np.trace(covariance)/31)
        np.linalg.cholesky(matrix)
        denominator=constraint@matrix@constraint
        assert np.isfinite(denominator) and denominator>0
        allocation=-(matrix@constraint)[1:]/denominator
        allocations.append(np.broadcast_to(allocation,(289,30)))
        totals.append(np.broadcast_to(points["future_"+kind][:,:1],(289,30)))
    # Four fields, not four independent teachers:median/mean allocation and total.
    return np.stack([*allocations,*totals])


def columns(p,fields):
    ramp=lambda value,lo,hi:np.clip((value-lo)/(hi-lo),0.,1.)
    bottom_total=p.sum(axis=1)[:,None]
    median=fields[0]*(fields[2]-bottom_total)
    mean=fields[1]*(fields[3]-bottom_total)
    delta=np.clip(np.stack([median,mean,median,median,mean]),-.18*p,.18*p)
    delta[2]*=1-ramp(p,2e5,6e5)
    delta[3]*=ramp(p,2e5,5e5)*(1-ramp(p,9e5,1.5e6))
    delta[4]*=ramp(p,7e5,1.5e6)
    return delta.reshape(5,-1).T


class Risk(previous.Risk):
    def __init__(self,case,fields):
        core.Risk.__init__(self,case)
        self.d=columns(case["p"],fields)


def merge(cases,origins):
    return {k:np.concatenate([cases[o][k] for o in origins],axis=0) for k in ("p","y","minutes")}


def identity():
    return {"source":core.sha(Path(__file__)),"plan":core.sha(HERE/"PLAN.json"),
        "preparer":core.sha(HERE/"prepare.py"),"worker":core.sha(HERE/"run_aggregate.py"),
        "environment":core.sha(HERE/"trained/environment.json"),"checkpoint":core.sha(HERE/"checkpoint.json"),
        "parent_blend":core.sha(SHARED/"study.py"),"core":core.sha(core.HERE/"residual.py"),
        "proxy":core.sha(core.HERE/"weekday_proxies.npz"),
        "inputs":{str(o):core.sha(HERE/"inputs"/f"{o}.npz") for o in core.FIT},
        "fit_teachers":{str(o):core.sha(HERE/"trained"/f"{o}.npz") for o in core.FIT}}


def fit_one(cases,diagonal):
    fields={o:teacher(o,diagonal) for o in core.FIT}
    risk=Risk(merge(cases,core.FIT),np.concatenate([fields[o] for o in core.FIT],axis=1))
    separate=[Risk(cases[o],fields[o]) for o in core.FIT]
    utility=np.array([.3,.3,.1,.15,.15])
    def value(v):return -v[-1]+.2*utility@risk.evaluate(v[:-1])[0]+.0001*np.sum(v[:-1]**2)
    def gradient(v):return np.r_[.2*utility@risk.evaluate(v[:-1])[1]+.0002*v[:-1],-1.]
    def constraint(v):return np.r_[.5-v[:-1].sum(),-risk.evaluate(v[:-1])[0]-v[-1],*[.01-r.evaluate(v[:-1])[0] for r in separate]]
    def jac(v):return np.vstack((np.r_[-np.ones(5),0.],np.c_[-risk.evaluate(v[:-1])[1],-np.ones(5)],*[np.c_[-r.evaluate(v[:-1])[1],np.zeros(5)] for r in separate]))
    fit=minimize(value,np.zeros(6),jac=gradient,method="SLSQP",bounds=[(0.,.5)]*5+[(0.,.05)],
        constraints={"type":"ineq","fun":constraint,"jac":jac},options={"maxiter":350,"ftol":1e-11})
    return {"weights":fit.x[:-1].tolist(),"fit_success":bool(fit.success and constraint(fit.x).min()>=-1e-8),
        "status":str(fit.message),"min_pooled_fit_gain_fraction":float(fit.x[-1])}


def select():
    path=HERE/"selection.json"
    if path.exists():raise FileExistsError(path)
    cases=previous.load_cases(core.FIT)
    main=fit_one(cases,False)
    control=fit_one(cases,True)
    main.update(identity=identity(),fit_origins=core.FIT,diagonal_control=control,
        **{"1439_truth_or_legacy_scores_loaded":False})
    core.write(path,main)
    print(core.json.dumps(main),flush=True)


def forecast(cases,weights,name,diagonal=False):
    rows,predictions={},{}
    for origin,c in cases.items():
        p=c["p"]
        q=p+(columns(p,teacher(origin,diagonal))@weights).reshape(p.shape)
        assert np.isfinite(q).all() and np.max(abs(np.log(q/p)))<=core.BOUND+1e-8
        rows[str(origin)]=core.compare(c["y"],p,q)
        predictions[f"{name}_{origin}"]=q
    pooled=core.compare(np.concatenate([c["y"] for c in cases.values()]),
        np.concatenate([c["p"] for c in cases.values()]),np.concatenate(list(predictions.values())))
    return {"windows":rows,"pooled":pooled},predictions


def evaluate():
    path=HERE/"selection.json"; lock=core.read(path)
    if lock["identity"]!=identity():raise ValueError("Frozen aggregate correction changed")
    weights=np.asarray(lock["weights"]); control_weights=np.asarray(lock["diagonal_control"]["weights"])
    for beta in (weights,control_weights):assert (beta>=0).all() and beta.sum()<=.5+1e-8
    fit_cases=previous.load_cases(core.FIT)
    fit,predictions=forecast(fit_cases,weights,"weekday_probability")
    control,control_predictions=forecast(fit_cases,control_weights,"diagonal_control",True)
    predictions.update(control_predictions)
    fit_ok=bool(lock["fit_success"] and min(fit["pooled"]["gain_pct"])>=.1-1e-8 and
        all(min(w["gain_pct"])>=-1.-1e-8 for w in fit["windows"].values()))
    control_ok=bool(lock["diagonal_control"]["fit_success"] and
        min(fit["pooled"]["gain_pct"])-min(control["pooled"]["gain_pct"])>=.01-1e-8)
    proceed=fit_ok and control_ok
    report={"selection_sha256":core.sha(path),"fit":fit,"diagonal_control":control,
        "gates":{"fit_pooled":fit_ok,"matched_control":control_ok},
        "stopped_before_diagnostic":not proceed,"1439_scored":False,"legacy_scored":False,
        "sunday_development_or_reserve_scored":False,"offline_gate_passed":False,
        "accepted_improvement_count":0,"pending_three_reviews":True,"formal_csv":None,
        "official_submission":False,"official_five_percent_verified":False}
    if proceed:
        cases=previous.load_cases(core.ORIGINS)
        main,predictions=forecast(cases,weights,"weekday_probability")
        legacy={}
        for name,frames in previous.fixed_legacy.load(core.ORIGINS).items():
            adjusted={o:dict(cases[o],p=p) for o,p in frames.items()}
            legacy[name],current=forecast(adjusted,weights,name);predictions.update(current)
        friday_ok=min(main["windows"]["1439"]["gain_pct"])>=.05
        pooled_ok=min(main["pooled"]["gain_pct"])>=.05
        legacy_ok=all(min(r["pooled"]["gain_pct"])>=-1e-8 and
            all(min(w["gain_pct"])>=-1.-1e-8 for w in r["windows"].values()) for r in legacy.values())
        report.update(weekday_proxy=main,legacy_stress_not_sealed_sunday=legacy,**{"1439_scored":True,"legacy_scored":True})
        report["gates"].update({"1439":bool(friday_ok),"pooled":bool(pooled_ok),"legacy":bool(legacy_ok)})
        report["offline_gate_passed"]=bool(friday_ok and pooled_ok and legacy_ok)
    np.savez_compressed(HERE/"predictions.npz",**predictions)
    report["prediction_sha256"]=core.sha(HERE/"predictions.npz")
    core.write(HERE/"evaluation.json",report)
    print(core.json.dumps({"gates":report["gates"],"fit":fit,"control":control,"1439_scored":report["1439_scored"]}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("select","evaluate"))
    {"select":select,"evaluate":evaluate}[parser.parse_args().stage]()
