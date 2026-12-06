"""Matched cross-series forecast-error calibration with signed bounded residuals."""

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


prior=module("fixed_signed_parents",HERE.parent/"signed_cached_residual_20261111/study.py")
previous=prior.previous
core=prior.core
N=15


@lru_cache(maxsize=None)
def new_teacher(origin,arm):
    n=origin-290
    forecasts=[]
    env=core.read(HERE/"trained/environment.json")
    assert env["trainer_sha256"]==core.sha(HERE/"train_teachers.py")
    assert env["helper_sha256"]==core.sha(HERE/"common.py")
    for seed in (1903,42):
        path=HERE/"trained"/f"{n}_{arm}_s{seed}.npz"
        meta=core.read(path.with_suffix(".json"))
        assert meta["forecast_sha256"]==core.sha(path)
        assert meta["trainer_sha256"]==core.sha(HERE/"train_teachers.py")
        assert meta["helper_sha256"]==core.sha(HERE/"common.py")
        assert meta["plan_sha256"]==core.sha(HERE/"PLAN.json")
        assert meta["input_sha256"]==core.sha(HERE/"inputs"/f"{n}.npz")
        assert meta["max_training_label_weekday"]==n-1 and not meta["sunday_used"]
        assert meta["train_rows"]==(n-288)*(217 if arm=="pooled217" else 30)
        for key,value in meta["bank_sources"].items():
            j,family=key.split("_")
            assert core.sha(HERE/f"bank_{family}"/f"{j}.npz")==value
        for model in meta["models"]:
            assert core.sha(HERE/"trained/models"/model["model_file"])==model["model_sha256"]
        with np.load(path,allow_pickle=False) as data:forecasts.append(data["cell30"].copy())
    result=np.stack(forecasts)
    assert result.shape==(2,5,289,30) and np.isfinite(result).all() and (result>=0).all()
    return result


def columns(p,origin,arm="pooled217"):
    return np.concatenate([prior.columns(p,origin),previous.columns(p,new_teacher(origin,arm))],axis=1)


class Risk(previous.Risk):
    def __init__(self,case,directions):
        core.Risk.__init__(self,case)
        self.d=directions


def merge(cases):
    return {k:np.concatenate([c[k] for c in cases.values()],axis=0) for k in ("p","y","minutes")}


def identity():
    return {"source":core.sha(Path(__file__)),"plan":core.sha(HERE/"PLAN.json"),
        "preparer":core.sha(HERE/"prepare.py"),"helper":core.sha(HERE/"common.py"),
        "preflight":core.sha(HERE/"preflight.py"),"source_preflight":core.sha(HERE/"source_preflight.json"),
        "training":core.sha(HERE/"train_teachers.py"),"bank_worker":core.sha(HERE/"run_bank.py"),
        "training_environment":core.sha(HERE/"trained/environment.json"),"fixed_parents":prior.identity(),
        "inputs":{str(n):core.sha(HERE/"inputs"/f"{n}.npz") for n in (288,571,576,860)},
        "banks":{f"{family}_{n}":core.sha(HERE/f"bank_{family}"/f"{n}.npz") for family in ("chronos","cisco") for n in (288,571,576,860)},
        "bank_environments":{family:core.sha(HERE/f"bank_{family}/environment.json") for family in ("chronos","cisco")},
        "bank_source_identities":{family:core.sha(HERE/f"bank_{family}/source_identity.json") for family in ("chronos","cisco")},
        "checkpoint_metadata":{family:core.sha(HERE/"checkpoints"/f"{family}.json") for family in ("chronos","cisco")},
        "fit_teachers":{f"{n}_{arm}_{seed}":core.sha(HERE/"trained"/f"{n}_{arm}_s{seed}.npz") for n in (571,860) for arm in ("pooled217","target30") for seed in (1903,42)}}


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
    control,control_predictions=forecast(cases,np.array(lock["target30_control"]["weights"]),"target30_control","target30")
    predictions.update(control_predictions)
    fit_ok=bool(lock["fit_success"] and min(main["pooled"]["gain_pct"])>=.1-1e-8 and
        all(min(w["gain_pct"])>=-1.-1e-8 for w in main["windows"].values()))
    control_ok=bool(lock["target30_control"]["fit_success"] and
        min(main["pooled"]["gain_pct"])-min(control["pooled"]["gain_pct"])>=.01-1e-8)
    return main,control,predictions,fit_ok,control_ok


def evaluate():
    path=HERE/"selection.json";lock=core.read(path)
    if lock["identity"]!=identity():raise ValueError("Signed correction identity changed")
    for weights in (lock["weights"],lock["target30_control"]["weights"]):assert np.abs(weights).sum()<=.5+1e-8
    fit,control,predictions,fit_ok,control_ok=fit_reports(lock)
    proceed=fit_ok and control_ok
    report={"selection_sha256":core.sha(path),"fit":fit,"target30_control":control,
        "gates":{"fit_pooled":fit_ok,"matched_control":control_ok},"stopped_before_diagnostic":not proceed,
        "1439_scored":False,"legacy_scored":False,"sunday_development_or_reserve_scored":False,
        "offline_gate_passed":False,"accepted_improvement_count":0,"pending_three_reviews":True,
        "formal_csv":None,"official_submission":False,"official_five_percent_verified":False}
    if proceed:
        if not (HERE/"trained/1149_pooled217_s1903.npz").exists():
            raise FileNotFoundError("FIT passed: prepare864/1149banks and train fixedpooledteacher1149 beforediagnostic labels are loaded")
        new_teacher(1439,"pooled217")
        prior.raw_teachers(1439)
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
