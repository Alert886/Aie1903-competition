"""Conic replication of Trial20; same predictors, risks and physical envelope."""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import cvxpy as cp
import numpy as np

HERE=Path(__file__).resolve().parent
path=HERE.parent/"pointwise_output_bound_20261112/study.py"
sys.path.insert(0,str(path.parent))
spec=importlib.util.spec_from_file_location("conic_parent",path)
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
core=parent.core
previous=parent.previous
N=25
SCALE=1e6
SETTINGS={"max_iter":300,"tol_gap_abs":1e-9,"tol_gap_rel":1e-9,"tol_feas":1e-9,"max_threads":1}


def identity():
    return {"source":core.sha(Path(__file__)),"plan":core.sha(HERE/"PLAN.json"),
        "environment":core.sha(HERE/"environment.json"),"requirements":core.sha(HERE/"requirements.txt"),
        "parent":parent.identity()}


def risk_expression(risk,error,absolute):
    ab=risk.abs_weights@(absolute*SCALE)
    rms=cp.norm(error,2)*SCALE/(np.sqrt(len(risk.y))*risk.ref[1])
    return cp.hstack([ab[0],rms,ab[1],ab[2],ab[3]])-1.


def fit(cases):
    started=time.perf_counter()
    directions={o:parent.columns(c["p"],o) for o,c in cases.items()}
    joined=parent.parent.merge(cases)
    d=np.concatenate(list(directions.values()),axis=0)
    risk=parent.Risk(joined,d)
    separate=[parent.Risk(c,directions[o]) for o,c in cases.items()]
    control=parent.frozen_control();beta0=np.array(control["weights"])
    floor=risk.evaluate(beta0)[0]
    ratio=d/risk.p[:,None]
    beta=cp.Variable(N,name="beta")
    absolute=cp.Variable(len(risk.y),nonneg=True,name="absolute_scaled_error")
    gain=cp.Variable(name="minimum_gain")
    error=(risk.p-risk.y+d@beta)/SCALE
    pooled=risk_expression(risk,error,absolute)
    constraints=[absolute>=error,absolute>=-error,beta>=-.5,beta<=.5,
        ratio@beta>=-.09,ratio@beta<=.09,gain>=0.,gain<=.05,pooled<=-gain,pooled<=floor]
    begin=0
    for r in separate:
        end=begin+len(r.y)
        constraints.append(risk_expression(r,error[begin:end],absolute[begin:end])<=.01)
        begin=end
    assert begin==len(risk.y)

    def numeric(weights,t,required=None):
        values=risk.evaluate(weights)[0]
        margins=[np.max(values-floor),np.max(values+t),max(np.max(np.abs(ratio@weights))-.09,0.),
            max(np.max(np.abs(weights))-.5,0.),max(-t,t-.05,0.)]
        margins.extend(np.max(r.evaluate(weights)[0]-.01) for r in separate)
        if required is not None:margins.append(required-t)
        return {"max_violation_fraction":float(max(margins)),"actual_min_gain_fraction":float(-values.max()),
            "losses":values.tolist(),"physical_excess_fraction":float(max(np.max(np.abs(ratio@weights))-.09,0.))}

    def solve(problem,stage,required=None):
        assert problem.is_dcp()
        print(stage,"CONIC_START",len(risk.y),"POINTS",flush=True)
        try:
            problem.solve(solver=cp.CLARABEL,warm_start=False,canon_backend="SCIPY",verbose=False,**SETTINGS)
        except Exception as error_message:
            core.write(HERE/"solver_failure.json",{"stage":stage,"error":repr(error_message),"identity":identity()})
            raise
        if beta.value is None or gain.value is None:
            core.write(HERE/"solver_failure.json",{"stage":stage,"status":problem.status,"identity":identity()})
            raise RuntimeError("Conic solve returned no parameter values")
        weights=np.asarray(beta.value,dtype=float).ravel().copy();t=float(gain.value)
        check=numeric(weights,t,required)
        success=bool(problem.status==cp.OPTIMAL and np.isfinite(weights).all() and np.isfinite(t) and
            check["max_violation_fraction"]<=1e-8)
        result={"weights":weights.tolist(),"fit_success":success,"status":str(problem.status),
            "iterations":int(problem.solver_stats.num_iters),"objective":float(problem.value),
            "solver_seconds":float(problem.solver_stats.solve_time),"gain_variable_fraction":t,
            "numeric_check":check,"minimum_required_gain_fraction":required}
        print(stage,"CONIC_END",success,"MIN_GAIN",check["actual_min_gain_fraction"],
            "WALL_SECONDS",time.perf_counter()-started,flush=True)
        return result

    primary=solve(cp.Problem(cp.Maximize(gain),constraints),"PRIMARY")
    record={"primary":primary,"retained_loss_floor":floor.tolist(),"old_L1_capacity_bound_applies":False}
    if not primary["fit_success"]:
        return dict(record,weights=primary["weights"],fit_success=False,secondary=None,
            status="Primary failed; no secondary solve",seconds=time.perf_counter()-started)
    required=primary["numeric_check"]["actual_min_gain_fraction"]-1e-8
    utility=np.array([.3,.3,.1,.15,.15])
    objective=utility@pooled+.0001*cp.sum_squares(beta)+.000001*cp.norm1(beta)
    secondary=solve(cp.Problem(cp.Minimize(objective),constraints+[gain>=required]),"SECONDARY",required)
    weights=secondary["weights"]
    return dict(record,secondary=secondary,weights=weights,l1=float(np.abs(weights).sum()),
        fit_success=secondary["fit_success"],status=secondary["status"],seconds=time.perf_counter()-started)


def select():
    output=HERE/"selection.json"
    if output.exists():raise FileExistsError(output)
    result=fit(previous.load_cases(core.FIT))
    result.update(identity=identity(),fit_origins=core.FIT,control=parent.frozen_control(),
        **{"1439_truth_or_teacher_or_legacy_loaded":False})
    core.write(output,result)


def fit_reports(lock):return parent.fit_reports(lock)


def evaluate():
    path=HERE/"selection.json";lock=core.read(path)
    if lock["identity"]!=identity():raise ValueError("Conic replication identity changed")
    assert np.max(np.abs(lock["weights"]))<=.5+1e-8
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
