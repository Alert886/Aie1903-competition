"""FIT-only controlled combination of frozen aligned and cross-series directions."""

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


aligned=module("combo_aligned",HERE.parent/"cisco_aligned_rollout_20261111/study.py")
cross=module("combo_cross",HERE.parent/"crossseries_forecast_risk_20261111/study.py")
previous=aligned.previous
core=aligned.core
N=15


def columns(p,origin,arm="pooled217"):
    assert origin in core.FIT,"No late teacher accessed in FIT phase"
    return np.concatenate([aligned.columns(p,origin),previous.columns(p,cross.new_teacher(origin,arm))],axis=1)


class Risk(previous.Risk):
    def __init__(self,case,directions):
        core.Risk.__init__(self,case)
        self.d=directions


def merge(cases):
    return {k:np.concatenate([c[k] for c in cases.values()],axis=0) for k in ("p","y","minutes")}


def identity():
    return {"source":core.sha(Path(__file__)),"plan":core.sha(HERE/"PLAN.json"),
        "aligned_parent":aligned.identity(),"crossseries_parent":cross.identity(),
        "retained16_selection":core.sha(aligned.HERE/"selection.json")}


def fit_one(cases,arm):
    directions={o:columns(c["p"],o,arm) for o,c in cases.items()}
    risk=Risk(merge(cases),np.concatenate(list(directions.values()),axis=0))
    separate=[Risk(c,directions[o]) for o,c in cases.items()]
    utility=np.array([.3,.3,.1,.15,.15])
    def value(v):return -v[-1]+.2*utility@risk.evaluate(v[:N])[0]+.0001*np.sum(v[:N]**2)+.000001*v[N:2*N].sum()
    def gradient(v):return np.r_[.2*utility@risk.evaluate(v[:N])[1]+.0002*v[:N],np.full(N,.000001),-1.]
    def constraint(v):return np.r_[.5-v[N:2*N].sum(),-risk.evaluate(v[:N])[0]-v[-1],*[.01-r.evaluate(v[:N])[0] for r in separate],v[N:2*N]-v[:N],v[N:2*N]+v[:N]]
    def jac(v):
        width=2*N+1
        normrow=np.zeros(width);normrow[N:2*N]=-1.
        main=np.zeros((5,width));main[:,:N]=-risk.evaluate(v[:N])[1];main[:,-1]=-1.
        rows=[normrow[None],main]
        for r in separate:
            row=np.zeros((5,width));row[:,:N]=-r.evaluate(v[:N])[1];rows.append(row)
        rows.extend([np.c_[-np.eye(N),np.eye(N),np.zeros(N)],np.c_[np.eye(N),np.eye(N),np.zeros(N)]])
        return np.vstack(rows)
    fit=minimize(value,np.zeros(2*N+1),jac=gradient,method="SLSQP",bounds=[(-.5,.5)]*N+[(0.,.5)]*N+[(0.,.05)],
        constraints={"type":"ineq","fun":constraint,"jac":jac},options={"maxiter":350,"ftol":1e-11})
    return {"weights":fit.x[:N].tolist(),"l1":float(abs(fit.x[:N]).sum()),
        "fit_success":bool(fit.success and constraint(fit.x).min()>=-1e-8),"status":str(fit.message),
        "min_pooled_fit_gain_fraction":float(fit.x[-1]),"iterations":int(fit.nit)}


def select():
    path=HERE/"selection.json"
    if path.exists():raise FileExistsError(path)
    cases=previous.load_cases(core.FIT)
    main=fit_one(cases,"pooled217");control=fit_one(cases,"target30")
    main.update(identity=identity(),fit_origins=core.FIT,target30_control=control,
        **{"1439_truth_or_teacher_or_legacy_loaded":False})
    core.write(path,main);print(core.json.dumps(main),flush=True)


def forecast(cases,weights,name,arm="pooled217"):
    rows,predictions={},{}
    for origin,c in cases.items():
        p=c["p"];q=p+(columns(p,origin,arm)@weights).reshape(p.shape)
        assert np.isfinite(q).all() and np.max(abs(np.log(q/p)))<=core.BOUND+1e-8
        rows[str(origin)]=core.compare(c["y"],p,q);predictions[f"{name}_{origin}"]=q
    pooled=core.compare(np.concatenate([c["y"] for c in cases.values()]),
        np.concatenate([c["p"] for c in cases.values()]),np.concatenate(list(predictions.values())))
    return {"windows":rows,"pooled":pooled},predictions


def fit_reports(lock):
    cases=previous.load_cases(core.FIT)
    main,predictions=forecast(cases,np.array(lock["weights"]),"weekday_probability")
    control,controls=forecast(cases,np.array(lock["target30_control"]["weights"]),"target30_control","target30")
    old=core.read(aligned.HERE/"selection.json")
    assert old["identity"]==aligned.identity() and old["fit_success"]
    retained,reference=aligned.forecast(cases,np.array(old["weights"]),"retained16")
    predictions.update(controls);predictions.update(reference)
    a=np.array(main["pooled"]["gain_pct"]);b=np.array(control["pooled"]["gain_pct"]);c=np.array(retained["pooled"]["gain_pct"])
    fit_ok=bool(lock["fit_success"] and a.min()>=.1-1e-8 and
        all(min(w["gain_pct"])>=-1.-1e-8 for w in main["windows"].values()))
    control_ok=bool(lock["target30_control"]["fit_success"] and a.min()-b.min()>=.01-1e-8)
    retained_ok=bool((a>=c-1e-8).all() and a.min()-c.min()>=.01-1e-8)
    return main,control,retained,predictions,fit_ok,control_ok,retained_ok


def evaluate():
    path=HERE/"selection.json";lock=core.read(path)
    if lock["identity"]!=identity():raise ValueError("Controlled combination identity changed")
    for weights in (lock["weights"],lock["target30_control"]["weights"]):assert np.abs(weights).sum()<=.5+1e-8
    main,control,retained,predictions,*checks=fit_reports(lock)
    proceed=all(checks)
    report={"selection_sha256":core.sha(path),"fit":main,"target30_control":control,"retained16":retained,
        "gates":dict(zip(("fit_pooled","matched_control","retained_reference"),checks)),
        "stopped_before_diagnostic":not proceed,"requires_postfreeze_diagnostic":proceed,
        "1439_scored":False,"legacy_scored":False,"sunday_development_or_reserve_scored":False,
        "offline_gate_passed":False,"accepted_improvement_count":0,"pending_three_reviews":True,
        "formal_csv":None,"official_submission":False,"official_one_percent_verified":False,"official_target_each_gain_pct":1}
    np.savez_compressed(HERE/"predictions.npz",**predictions)
    report["prediction_sha256"]=core.sha(HERE/"predictions.npz")
    core.write(HERE/"evaluation.json",report)
    print(core.json.dumps({"gates":report["gates"],"main":main["pooled"]["gain_pct"],
        "control":control["pooled"]["gain_pct"],"retained16":retained["pooled"]["gain_pct"]}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("select","evaluate"))
    {"select":select,"evaluate":evaluate}[parser.parse_args().stage]()
