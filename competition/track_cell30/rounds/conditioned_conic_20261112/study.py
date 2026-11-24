"""Diagonally preconditioned conic replication; exactly the same predictor class."""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import cvxpy as cp
import numpy as np

HERE=Path(__file__).resolve().parent
path=HERE.parent/"conic_pointwise_20261112/study.py"
sys.path.insert(0,str(path.parent))
spec=importlib.util.spec_from_file_location("conic_parent",path)
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
core=parent.core
previous=parent.previous
N=25
SETTINGS={"max_iter":300,"tol_gap_abs":1e-9,"tol_gap_rel":1e-9,"tol_feas":1e-9,"max_threads":1}


def identity():
    return {"source":core.sha(Path(__file__)),"plan":core.sha(HERE/"PLAN.json"),
        "environment":core.sha(HERE/"environment.json"),"requirements":core.sha(HERE/"requirements.txt"),
        "parent":parent.identity()}


def risk_expression(risk,error,absolute,gamma):
    ab=(risk.abs_weights/gamma[None,:])@absolute
    rms=cp.norm(cp.multiply(1./(gamma*np.sqrt(len(risk.y))*risk.ref[1]),error),2)
    return cp.hstack([ab[0],rms,ab[1],ab[2],ab[3]])-1.


def fit(cases):
    started=time.perf_counter()
    directions={o:parent.parent.columns(c["p"],o) for o,c in cases.items()}
    joined=parent.parent.parent.merge(cases)
    d=np.concatenate(list(directions.values()),axis=0)
    risk=parent.parent.Risk(joined,d)
    separate=[parent.parent.Risk(c,directions[o]) for o,c in cases.items()]
    control=parent.parent.frozen_control();beta0=np.array(control["weights"])
    floor=risk.evaluate(beta0)[0]
    ratio=d/risk.p[:,None]
    gamma=np.maximum(risk.abs_weights.max(axis=0),1./(np.sqrt(len(risk.y))*risk.ref[1]))
    begin=0
    for r in separate:
        end=begin+len(r.y)
        gamma[begin:end]=np.maximum(gamma[begin:end],
            np.maximum(r.abs_weights.max(axis=0),1./(np.sqrt(len(r.y))*r.ref[1])))
        begin=end
    assert (gamma>0).all() and np.isfinite(gamma).all()
    beta=cp.Variable(N,name="beta")
    absolute=cp.Variable(len(risk.y),nonneg=True,name="absolute_conditioned_error")
    gain=cp.Variable(name="minimum_gain")
    error=cp.multiply(gamma,risk.p-risk.y+d@beta)
    pooled=risk_expression(risk,error,absolute,gamma)
    constraints=[absolute>=error,absolute>=-error,beta>=-.5,beta<=.5,
        ratio@beta>=-.09,ratio@beta<=.09,gain>=0.,gain<=.05,pooled<=-gain,pooled<=floor]
    expressions=[(risk,pooled,0,len(risk.y))]
    begin=0
    for r in separate:
        end=begin+len(r.y)
        expression=risk_expression(r,error[begin:end],absolute[begin:end],gamma[begin:end])
        constraints.append(expression<=.01);expressions.append((r,expression,begin,end));begin=end
    assert begin==len(risk.y)
    errors=[];coefficients=[]
    for r,expression,lo,hi in expressions:
        g=gamma[lo:hi]
        coefficients.extend([float(np.max(r.abs_weights/g[None,:])),float(np.max(1./(g*np.sqrt(len(r.y))*r.ref[1])))])
        for weights in (np.zeros(N),beta0):
            beta.value=weights;absolute.value=np.abs(gamma*(risk.p-risk.y+d@weights))
            errors.append(float(np.max(np.abs(expression.value-r.evaluate(weights)[0]))))
    assert max(coefficients)<=1.+1e-12 and max(errors)<=1e-12
    conditioning={"gamma_min":float(gamma.min()),"gamma_max":float(gamma.max()),
        "maximum_risk_coefficient":max(coefficients),"equivalence_errors":errors}
    print("CONDITIONING_PREFLIGHT_PASS",conditioning,flush=True)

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
        backend=problem._solver_cache[cp.CLARABEL];info=backend.get_info()
        backend_info={k:float(getattr(info,k)) for k in ("cost_primal","cost_dual","res_primal","res_dual","gap_abs","gap_rel","ktratio")}
        backend_info["status"]=str(info.status)
        result={"clarabel_info":backend_info,"weights":weights.tolist(),"fit_success":success,"status":str(problem.status),
            "iterations":int(problem.solver_stats.num_iters),"objective":float(problem.value),
            "solver_seconds":float(problem.solver_stats.solve_time),"gain_variable_fraction":t,
            "numeric_check":check,"minimum_required_gain_fraction":required}
        print(stage,"CONIC_END",success,"MIN_GAIN",check["actual_min_gain_fraction"],
            "WALL_SECONDS",time.perf_counter()-started,flush=True)
        return result

    primary=solve(cp.Problem(cp.Maximize(gain),constraints),"PRIMARY")
    record={"conditioning":conditioning,"primary":primary,"retained_loss_floor":floor.tolist(),"old_L1_capacity_bound_applies":False}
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
    result.update(identity=identity(),fit_origins=core.FIT,control=parent.parent.frozen_control(),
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
