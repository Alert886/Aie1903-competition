"""Compare signed and unsigned shared residuals on two frozen causal teachers."""

import argparse
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent


def module(name,path):
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path)
    loaded=importlib.util.module_from_spec(spec);spec.loader.exec_module(loaded)
    return loaded


foundation=module("joint_foundation",HERE.parent/"foundation_exact_risk_residual_20261111/study.py")
cisco=module("joint_cisco",HERE.parent/"cisco_forecast_residual_20261111/study.py")
previous=foundation.previous
core=foundation.core
N=10


@lru_cache(maxsize=None)
def raw_teachers(origin):
    a=foundation.teacher(origin)
    if origin in core.FIT:
        b=cisco.teacher(origin)
    else:
        if origin!=1439:raise ValueError(origin)
        child=HERE/"diagnostic_cisco"
        path=child/"trained/1439.npz"
        info=core.read(path.with_suffix(".json"))
        assert info["forecast_sha256"]==core.sha(path)
        assert info["script_sha256"]==core.sha(cisco.HERE/"run_cisco.py")
        assert info["plan_sha256"]==core.sha(HERE/"PLAN.json")
        assert info["checkpoint_sha256"]==core.sha(cisco.HERE/"checkpoint.json")
        assert info["input_sha256"]==core.sha(child/"inputs/1439.npz")
        assert info["max_label_weekday"]<1439-290
        assert core.sha(child/"trained/environment.json")==core.sha(cisco.HERE/"trained/environment.json")
        assert core.sha(child/"trained/source_identity.json")==core.sha(cisco.HERE/"trained/source_identity.json")
        with np.load(path,allow_pickle=False) as data:b=data["cell30"].copy()
    assert a.shape==(2,5,289,30) and b.shape==(5,289,30)
    return a,b


def columns(p,origin):
    a,b=raw_teachers(origin)
    return np.concatenate([previous.columns(p,a),cisco.columns(p,b)],axis=1)


class Risk(previous.Risk):
    def __init__(self,case,directions):
        core.Risk.__init__(self,case)
        self.d=directions


def merge(cases):
    return {k:np.concatenate([c[k] for c in cases.values()],axis=0) for k in ("p","y","minutes")}


def identity():
    return {"source":core.sha(Path(__file__)),"plan":core.sha(HERE/"PLAN.json"),
        "foundation_parent":foundation.identity(),"cisco_parent":cisco.identity(),
        "core":core.sha(core.HERE/"residual.py"),
        "proxy":core.sha(core.HERE/"weekday_proxies.npz")}


def fit_one(cases,signed):
    directions={o:columns(c["p"],o) for o,c in cases.items()}
    risk=Risk(merge(cases),np.concatenate(list(directions.values()),axis=0))
    separate=[Risk(c,directions[o]) for o,c in cases.items()]
    utility=np.array([.3,.3,.1,.15,.15])
    def split(v):
        beta=v[:N]
        norm=v[N:2*N].sum() if signed else beta.sum()
        return beta,norm
    def value(v):
        beta,norm=split(v)
        return -v[-1]+.2*utility@risk.evaluate(beta)[0]+.0001*np.sum(beta**2)+.000001*norm
    def gradient(v):
        beta,_=split(v)
        g=.2*utility@risk.evaluate(beta)[1]+.0002*beta
        return np.r_[g,np.full(N,.000001),-1.] if signed else np.r_[g+.000001,-1.]
    def constraint(v):
        beta,norm=split(v)
        result=np.r_[.5-norm,-risk.evaluate(beta)[0]-v[-1],*[.01-r.evaluate(beta)[0] for r in separate]]
        return np.r_[result,v[N:2*N]-beta,v[N:2*N]+beta] if signed else result
    def jac(v):
        beta,_=split(v)
        width=2*N+1 if signed else N+1
        normrow=np.zeros(width);normrow[N:2*N]=-1. if signed else 0.
        if not signed:normrow[:N]=-1.
        main=np.zeros((5,width));main[:,:N]=-risk.evaluate(beta)[1];main[:,-1]=-1.
        rows=[normrow[None],main]
        for r in separate:
            row=np.zeros((5,width));row[:,:N]=-r.evaluate(beta)[1];rows.append(row)
        if signed:
            rows.extend([np.c_[-np.eye(N),np.eye(N),np.zeros(N)],np.c_[np.eye(N),np.eye(N),np.zeros(N)]])
        return np.vstack(rows)
    bounds=([(-.5,.5)]*N+[(0.,.5)]*N if signed else [(0.,.5)]*N)+[(0.,.05)]
    fit=minimize(value,np.zeros(len(bounds)),jac=gradient,method="SLSQP",bounds=bounds,
        constraints={"type":"ineq","fun":constraint,"jac":jac},options={"maxiter":350,"ftol":1e-11})
    return {"weights":fit.x[:N].tolist(),"l1":float(abs(fit.x[:N]).sum()),
        "fit_success":bool(fit.success and constraint(fit.x).min()>=-1e-8),"status":str(fit.message),
        "min_pooled_fit_gain_fraction":float(fit.x[-1]),"iterations":int(fit.nit)}


def select():
    path=HERE/"selection.json"
    if path.exists():raise FileExistsError(path)
    cases=previous.load_cases(core.FIT)
    main=fit_one(cases,True);control=fit_one(cases,False)
    main.update(identity=identity(),fit_origins=core.FIT,unsigned_control=control,
        **{"1439_truth_or_teacher_or_legacy_loaded":False})
    core.write(path,main);print(core.json.dumps(main),flush=True)


def forecast(cases,weights,name):
    rows,predictions={},{}
    for origin,c in cases.items():
        p=c["p"];q=p+(columns(p,origin)@weights).reshape(p.shape)
        assert np.isfinite(q).all() and np.max(abs(np.log(q/p)))<=core.BOUND+1e-8
        rows[str(origin)]=core.compare(c["y"],p,q);predictions[f"{name}_{origin}"]=q
    pooled=core.compare(np.concatenate([c["y"] for c in cases.values()]),
        np.concatenate([c["p"] for c in cases.values()]),np.concatenate(list(predictions.values())))
    return {"windows":rows,"pooled":pooled},predictions


def fit_reports(lock):
    cases=previous.load_cases(core.FIT)
    main,predictions=forecast(cases,np.array(lock["weights"]),"weekday_probability")
    control,control_predictions=forecast(cases,np.array(lock["unsigned_control"]["weights"]),"unsigned_control")
    predictions.update(control_predictions)
    fit_ok=bool(lock["fit_success"] and min(main["pooled"]["gain_pct"])>=.1-1e-8 and
        all(min(w["gain_pct"])>=-1.-1e-8 for w in main["windows"].values()))
    control_ok=bool(lock["unsigned_control"]["fit_success"] and
        min(main["pooled"]["gain_pct"])-min(control["pooled"]["gain_pct"])>=.01-1e-8)
    return main,control,predictions,fit_ok,control_ok


def evaluate():
    path=HERE/"selection.json";lock=core.read(path)
    if lock["identity"]!=identity():raise ValueError("Signed correction identity changed")
    for weights in (lock["weights"],lock["unsigned_control"]["weights"]):assert np.abs(weights).sum()<=.5+1e-8
    fit,control,predictions,fit_ok,control_ok=fit_reports(lock)
    proceed=fit_ok and control_ok
    report={"selection_sha256":core.sha(path),"fit":fit,"unsigned_control":control,
        "gates":{"fit_pooled":fit_ok,"matched_control":control_ok},"stopped_before_diagnostic":not proceed,
        "1439_scored":False,"legacy_scored":False,"sunday_development_or_reserve_scored":False,
        "offline_gate_passed":False,"accepted_improvement_count":0,"pending_three_reviews":True,
        "formal_csv":None,"official_submission":False,"official_five_percent_verified":False}
    if proceed:
        if not (HERE/"diagnostic_cisco/trained/1439.npz").exists():
            raise FileNotFoundError("FIT passed: run frozenCisco recipe at1439 in thistrial childdir beforediagnostic labels are loaded")
        raw_teachers(1439)
        cases=previous.load_cases(core.ORIGINS)
        main,predictions=forecast(cases,np.array(lock["weights"]),"weekday_probability")
        legacy={}
        for name,frames in previous.fixed_legacy.load(core.ORIGINS).items():
            adjusted={o:dict(cases[o],p=p) for o,p in frames.items()}
            legacy[name],current=forecast(adjusted,np.array(lock["weights"]),name);predictions.update(current)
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
