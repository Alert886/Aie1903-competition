"""Direct physical output bounds, with frozen control and FIT-only selection."""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint,minimize

HERE=Path(__file__).resolve().parent
path=HERE.parent/"peer_forecast_transfer_20261112/study.py"
sys.path.insert(0,str(path.parent))
spec=importlib.util.spec_from_file_location("pointwise_parent",path)
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
core=parent.core
previous=parent.previous
Risk=parent.Risk
N=25
CAP=.09


def columns(p,origin):
    assert origin in core.FIT,"Only FIT contexts allowed during selection"
    return parent.columns(p,origin,"target29")


def frozen_control():
    lock=core.read(parent.HERE/"selection.json")
    assert lock["identity"]==parent.identity()
    control=lock["target29_control"]
    assert control["fit_success"] and np.abs(control["weights"]).sum()<=.5+1e-8
    return control


def identity():
    return {"source":core.sha(Path(__file__)),"plan":core.sha(HERE/"PLAN.json"),
        "environment":core.sha(HERE/"environment.json"),"parent":parent.identity(),
        "control_selection":core.sha(parent.HERE/"selection.json")}


def fit(cases):
    tick=time.perf_counter()
    directions={o:columns(c["p"],o) for o,c in cases.items()}
    joined=parent.merge(cases)
    d=np.concatenate(list(directions.values()),axis=0)
    risk=Risk(joined,d)
    separate=[Risk(c,directions[o]) for o,c in cases.items()]
    beta0=np.array(frozen_control()["weights"])
    floor=risk.evaluate(beta0)[0].copy()
    initial=np.r_[beta0,abs(beta0),-floor.max()]
    width=2*N+1
    ratio=d/joined["p"].ravel()[:,None]
    assert np.isfinite(ratio).all()
    physical=LinearConstraint(np.c_[ratio,np.zeros((len(ratio),N+1))],-CAP,CAP)
    def constraint(v):
        b=v[:N]
        return np.r_[-risk.evaluate(b)[0]-v[-1],*[.01-r.evaluate(b)[0] for r in separate],
            floor-risk.evaluate(b)[0],v[N:2*N]-b,v[N:2*N]+b]
    def jac(v):
        b=v[:N];main=np.zeros((5,width));main[:,:N]=-risk.evaluate(b)[1];main[:,-1]=-1.
        rows=[main]
        for r in separate:
            row=np.zeros((5,width));row[:,:N]=-r.evaluate(b)[1];rows.append(row)
        fixed=np.zeros((5,width));fixed[:,:N]=-risk.evaluate(b)[1];rows.append(fixed)
        rows.extend([np.c_[-np.eye(N),np.eye(N),np.zeros(N)],np.c_[np.eye(N),np.eye(N),np.zeros(N)]])
        return np.vstack(rows)
    def excess(v):return float(max(np.max(abs(ratio@v[:N]))-CAP,0.))
    bounds=[(-.5,.5)]*N+[(0.,.5)]*N+[(0.,.05)]
    print("PRIMARY_START",len(ratio),"PHYSICAL_POINTS",flush=True)
    primary=minimize(lambda v:-v[-1],initial,jac=lambda v:np.r_[np.zeros(2*N),-1.],method="SLSQP",
        bounds=bounds,constraints=[physical,{"type":"ineq","fun":constraint,"jac":jac}],
        options={"maxiter":350,"ftol":1e-11})
    primary_ok=bool(primary.success and constraint(primary.x).min()>=-1e-8 and excess(primary.x)<=1e-8)
    achieved=float(-risk.evaluate(primary.x[:N])[0].max())
    record={"primary":{"weights":primary.x[:N].tolist(),"fit_success":primary_ok,
        "status":str(primary.message),"iterations":int(primary.nit),"min_gain_fraction":achieved,
        "physical_violation_fraction":excess(primary.x)},"retained_loss_floor":floor.tolist()}
    print("PRIMARY_END",primary_ok,"MIN_GAIN",achieved,"SECONDS",time.perf_counter()-tick,flush=True)
    if not primary_ok:
        return dict(record,weights=primary.x[:N].tolist(),fit_success=False,secondary=None,
            status="Primary failed; no secondary optimization",seconds=time.perf_counter()-tick)
    required=achieved-1e-8
    utility=np.array([.3,.3,.1,.15,.15])
    def value(v):return utility@risk.evaluate(v[:N])[0]+.0001*np.sum(v[:N]**2)+.000001*v[N:2*N].sum()
    def gradient(v):return np.r_[utility@risk.evaluate(v[:N])[1]+.0002*v[:N],np.full(N,.000001),0.]
    def cons2(v):return np.r_[constraint(v),v[-1]-required]
    def jac2(v):return np.vstack([jac(v),np.r_[np.zeros(2*N),1.]])
    print("SECONDARY_START",flush=True)
    secondary=minimize(value,primary.x,jac=gradient,method="SLSQP",bounds=bounds,
        constraints=[physical,{"type":"ineq","fun":cons2,"jac":jac2}],options={"maxiter":350,"ftol":1e-11})
    ok=bool(secondary.success and cons2(secondary.x).min()>=-1e-8 and excess(secondary.x)<=1e-8)
    print("SECONDARY_END",ok,"SECONDS",time.perf_counter()-tick,flush=True)
    return dict(record,weights=secondary.x[:N].tolist(),l1=float(abs(secondary.x[:N]).sum()),fit_success=ok,
        status=str(secondary.message),seconds=time.perf_counter()-tick,
        secondary={"fit_success":ok,"iterations":int(secondary.nit),"status":str(secondary.message),
            "minimum_required_gain_fraction":required,"physical_violation_fraction":excess(secondary.x)},
        old_L1_capacity_bound_applies=False)


def select():
    output=HERE/"selection.json"
    if output.exists():raise FileExistsError(output)
    cases=previous.load_cases(core.FIT)
    result=fit(cases)
    result.update(identity=identity(),fit_origins=core.FIT,control=frozen_control(),
        **{"1439_truth_or_teacher_or_legacy_loaded":False})
    core.write(output,result)


def forecast(cases,weights):
    rows={};predictions={};clipping={}
    for origin,c in cases.items():
        p=c["p"];raw=(columns(p,origin)@weights).reshape(p.shape)
        delta=np.clip(raw,-CAP*p,CAP*p);q=p+delta
        assert np.isfinite(q).all() and np.max(abs(q/p-1))<=CAP+1e-10
        rows[str(origin)]=core.compare(c["y"],p,q);predictions[f"pointwise_{origin}"]=q
        clipping[str(origin)]={"count":int(np.count_nonzero(raw!=delta)),
            "maximum_raw_bound_excess_fraction":float(max(np.max(abs(raw/p))-CAP,0.))}
    pooled=core.compare(np.concatenate([c["y"] for c in cases.values()]),
        np.concatenate([c["p"] for c in cases.values()]),np.concatenate(list(predictions.values())))
    return {"windows":rows,"pooled":pooled,"prediction_clipping":clipping},predictions


def fit_reports(lock):
    cases=previous.load_cases(core.FIT)
    main,predictions=forecast(cases,np.array(lock["weights"]))
    control,old=parent.forecast(cases,np.array(lock["control"]["weights"]),"L1_control","target29")
    predictions.update(old)
    a=np.array(main["pooled"]["gain_pct"]);b=np.array(control["pooled"]["gain_pct"])
    fit_ok=bool(lock["fit_success"] and a.min()>=.1-1e-8 and
        all(min(w["gain_pct"])>=-1.-1e-8 for w in main["windows"].values()))
    control_ok=bool(lock["control"]["fit_success"] and (a>=b-1e-8).all() and a.min()-b.min()>=.01-1e-8)
    return main,control,predictions,fit_ok,control_ok


def evaluate():
    path=HERE/"selection.json";lock=core.read(path)
    if lock["identity"]!=identity():raise ValueError("Physical-bound identity changed")
    assert np.max(abs(lock["weights"]))<=.5+1e-8
    main,control,predictions,fit_ok,control_ok=fit_reports(lock)
    report={"selection_sha256":core.sha(path),"fit":main,"frozen_control_and_reference":control,
        "gates":{"fit_pooled":fit_ok,"frozen_control_and_reference":control_ok},
        "stopped_before_diagnostic":not(fit_ok and control_ok),"requires_postfreeze_diagnostic":bool(fit_ok and control_ok),
        "1439_scored":False,"legacy_scored":False,"sunday_development_or_reserve_scored":False,
        "old_L1_capacity_bound_applies":False,"offline_gate_passed":False,"pending_three_reviews":True,
        "accepted_improvement_count":0,"formal_csv":None,"official_submission":False,
        "official_target_each_gain_pct":1,"official_one_percent_verified":False}
    np.savez_compressed(HERE/"predictions.npz",**predictions)
    report["prediction_sha256"]=core.sha(HERE/"predictions.npz");core.write(HERE/"evaluation.json",report)
    print(core.json.dumps({"gates":report["gates"],"main":main["pooled"]["gain_pct"],
        "control":control["pooled"]["gain_pct"],"clipping":main["prediction_clipping"]}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("stage",choices=("select","evaluate"))
    {"select":select,"evaluate":evaluate}[parser.parse_args().stage]()
