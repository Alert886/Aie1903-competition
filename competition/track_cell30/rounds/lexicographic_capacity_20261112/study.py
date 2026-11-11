"""Lexicographic weakest-first fitting and a numerical fixed-bank capacity bound."""

import argparse
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize,linprog

HERE=Path(__file__).resolve().parent


def module(name,path):
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path)
    loaded=importlib.util.module_from_spec(spec);spec.loader.exec_module(loaded)
    return loaded


combo=module("lexicographic_combo",HERE.parent/"aligned_crossseries_combo_20261112/study.py")
aligned=combo.aligned
previous=combo.previous
core=combo.core
N=15
columns=combo.columns


class Risk(previous.Risk):
    def __init__(self,case,directions):
        core.Risk.__init__(self,case)
        self.d=directions


def merge(cases):
    return {k:np.concatenate([c[k] for c in cases.values()],axis=0) for k in ("p","y","minutes")}


def identity():
    return {"source":core.sha(Path(__file__)),"plan":core.sha(HERE/"PLAN.json"),
        "environment":core.sha(HERE/"environment.json"),
        "frozen_directions":combo.identity(),"retained16_selection":core.sha(aligned.HERE/"selection.json")}


def supporting_bound(risk,beta):
    r,j=risk.evaluate(beta)
    c=np.r_[-r+j@beta,.5]
    # |J.T lambda| <= u; sum lambda=1.
    a=np.r_[np.c_[j.T,-np.ones(N)],np.c_[-j.T,-np.ones(N)]]
    sol=linprog(c,A_ub=a,b_ub=np.zeros(2*N),A_eq=np.array([[1.,1.,1.,1.,1.,0.]]),
        b_eq=np.array([1.]),bounds=[(0.,1.)]*5+[(0.,None)],method="highs")
    if not sol.success:raise RuntimeError(sol.message)
    lam=np.maximum(sol.x[:5],0.);lam/=lam.sum();g=j.T@lam
    upper=float(-lam@r+g@beta+.5*np.max(abs(g)))
    return {"lambda":lam.tolist(),"at_beta":beta.tolist(),"losses":r.tolist(),
        "weighted_gradient":g.tolist(),"numerical_upper_gain_fraction":upper+1e-7,
        "numerical_allowance_fraction":1e-7,"current_attained_gain_fraction":float(-r.max()),
        "relaxation":"entire L1ball, ignoring retained/window constraints", "lp_success":True}


def fit_one(cases,arm):
    directions={o:columns(c["p"],o,arm) for o,c in cases.items()}
    risk=Risk(merge(cases),np.concatenate(list(directions.values()),axis=0))
    separate=[Risk(c,directions[o]) for o,c in cases.items()]
    old=core.read(aligned.HERE/"selection.json")
    assert old["identity"]==aligned.identity() and old["fit_success"]
    beta0=np.r_[old["weights"],np.zeros(5)]
    floor=risk.evaluate(beta0)[0].copy()
    initial=np.r_[beta0,abs(beta0),-floor.max()]
    utility=np.array([.3,.3,.1,.15,.15]);width=2*N+1
    def constraint(v):
        beta=v[:N]
        return np.r_[.5-v[N:2*N].sum(),-risk.evaluate(beta)[0]-v[-1],
            *[.01-r.evaluate(beta)[0] for r in separate],floor-risk.evaluate(beta)[0],
            v[N:2*N]-beta,v[N:2*N]+beta]
    def jac(v):
        beta=v[:N];normrow=np.zeros(width);normrow[N:2*N]=-1.
        main=np.zeros((5,width));main[:,:N]=-risk.evaluate(beta)[1];main[:,-1]=-1.
        rows=[normrow[None],main]
        for r in separate:
            row=np.zeros((5,width));row[:,:N]=-r.evaluate(beta)[1];rows.append(row)
        fixed=np.zeros((5,width));fixed[:,:N]=-risk.evaluate(beta)[1];rows.append(fixed)
        rows.extend([np.c_[-np.eye(N),np.eye(N),np.zeros(N)],np.c_[np.eye(N),np.eye(N),np.zeros(N)]])
        return np.vstack(rows)
    bounds=[(-.5,.5)]*N+[(0.,.5)]*N+[(0.,.05)]
    primary=minimize(lambda v:-v[-1],initial,jac=lambda v:np.r_[np.zeros(2*N),-1.],
        method="SLSQP",bounds=bounds,constraints={"type":"ineq","fun":constraint,"jac":jac},
        options={"maxiter":350,"ftol":1e-11})
    primary_ok=bool(primary.success and constraint(primary.x).min()>=-1e-8)
    attained=float(-risk.evaluate(primary.x[:N])[0].max())
    witness=supporting_bound(risk,primary.x[:N])
    record={"primary":{"weights":primary.x[:N].tolist(),"fit_success":primary_ok,
        "status":str(primary.message),"iterations":int(primary.nit),"achieved_min_gain_fraction":attained},
        "supporting_bound":witness,"retained_loss_floor":floor.tolist()}
    if not primary_ok:
        return dict(record,weights=primary.x[:N].tolist(),l1=float(abs(primary.x[:N]).sum()),
            fit_success=False,status="Primary failed; no secondary fitting",secondary=None)
    required=attained-1e-8
    def secondary_constraint(v):return np.r_[constraint(v),v[-1]-required]
    def secondary_jac(v):return np.vstack([jac(v),np.r_[np.zeros(2*N),1.]])
    def value(v):return utility@risk.evaluate(v[:N])[0]+.0001*np.sum(v[:N]**2)+.000001*v[N:2*N].sum()
    def gradient(v):return np.r_[utility@risk.evaluate(v[:N])[1]+.0002*v[:N],np.full(N,.000001),0.]
    secondary=minimize(value,primary.x,jac=gradient,method="SLSQP",bounds=bounds,
        constraints={"type":"ineq","fun":secondary_constraint,"jac":secondary_jac},
        options={"maxiter":350,"ftol":1e-11})
    final_ok=bool(secondary.success and secondary_constraint(secondary.x).min()>=-1e-8)
    return dict(record,weights=secondary.x[:N].tolist(),l1=float(abs(secondary.x[:N]).sum()),
        fit_success=final_ok,status=str(secondary.message),
        min_pooled_fit_gain_fraction=float(-risk.evaluate(secondary.x[:N])[0].max()),
        secondary={"fit_success":final_ok,"status":str(secondary.message),"iterations":int(secondary.nit),
            "minimum_required_gain_fraction":required})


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
        "capacity":{"main":lock["supporting_bound"],"target30_control":lock["target30_control"]["supporting_bound"]},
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
