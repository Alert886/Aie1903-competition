"""Freeze and gate nativeCisco multiresolution residuals before opening diagnostic labels."""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
SHARED = HERE.parent/"boosted_residual_20261111"
sys.path.insert(0, str(SHARED))
spec = importlib.util.spec_from_file_location("previous_bounded_risk", SHARED/"study.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
core = previous.core


def teacher(origin):
    file = HERE/"trained"/f"{origin}.npz"
    metadata = core.read(file.with_suffix(".json"))
    assert metadata["input_sha256"] == core.sha(HERE/"inputs"/f"{origin}.npz")
    assert metadata["forecast_sha256"] == core.sha(file)
    assert metadata["script_sha256"] == core.sha(HERE/"run_cisco.py")
    assert metadata["plan_sha256"] == core.sha(HERE/"PLAN.json")
    assert metadata["max_label_weekday"] < origin-290
    assert metadata["independent_teachers"] == 1
    assert metadata["checkpoint_sha256"] == core.sha(HERE/"checkpoint.json")
    with np.load(file, allow_pickle=False) as data:
        prediction = data["cell30"].copy()
    assert prediction.shape == (5,289,30) and np.isfinite(prediction).all() and (prediction>=0).all()
    return prediction


def columns(p, prediction):
    ramp = lambda value,lo,hi: np.clip((value-lo)/(hi-lo),0.,1.)
    delta = np.clip(prediction-p[None],-.18*p,.18*p)
    delta[2] *= 1-ramp(p,2e5,6e5)
    delta[3] *= ramp(p,2e5,5e5)*(1-ramp(p,9e5,1.5e6))
    delta[4] *= ramp(p,7e5,1.5e6)
    return delta.reshape(5,-1).T


class Risk(previous.Risk):
    def __init__(self,case,prediction):
        core.Risk.__init__(self,case)
        self.d = columns(case["p"],prediction)


def merge(cases, origins):
    return {k:np.concatenate([cases[o][k] for o in origins], axis=0) for k in ("p", "y", "minutes")}


def identity():
    return {"source":core.sha(Path(__file__)), "plan":core.sha(HERE/"PLAN.json"),
            "preparer":core.sha(HERE/"prepare.py"), "worker":core.sha(HERE/"run_cisco.py"),
            "environment":core.sha(HERE/"trained/environment.json"),
            "checkpoint":core.sha(HERE/"checkpoint.json"), "runtime_sources":core.sha(HERE/"trained/source_identity.json"),
            "parent_blend":core.sha(SHARED/"study.py"), "core":core.sha(core.HERE/"residual.py"),
            "proxy":core.sha(core.HERE/"weekday_proxies.npz"),
            "inputs":{str(o):core.sha(HERE/"inputs"/f"{o}.npz") for o in core.FIT},
            "fit_teachers":{str(o):core.sha(HERE/"trained"/f"{o}.npz") for o in core.FIT}}


def select():
    path = HERE/"selection.json"
    if path.exists():
        raise FileExistsError(path)
    cases = previous.load_cases(core.FIT)
    teachers = {o:teacher(o) for o in core.FIT}
    risk = Risk(merge(cases, core.FIT), np.concatenate([teachers[o] for o in core.FIT], axis=1))
    separate = [Risk(cases[o], teachers[o]) for o in core.FIT]
    utility = np.array([.3, .3, .1, .15, .15])

    def value(v):
        return -v[-1]+.2*utility@risk.evaluate(v[:-1])[0]+.0001*np.sum(v[:-1]**2)

    def gradient(v):
        return np.r_[.2*utility@risk.evaluate(v[:-1])[1]+.0002*v[:-1], -1.]

    def constraint(v):
        return np.r_[.5-v[:-1].sum(), -risk.evaluate(v[:-1])[0]-v[-1],
                     *[.01-r.evaluate(v[:-1])[0] for r in separate]]

    def jac(v):
        return np.vstack((np.r_[-np.ones(5), 0.], np.c_[-risk.evaluate(v[:-1])[1], -np.ones(5)],
                          *[np.c_[-r.evaluate(v[:-1])[1], np.zeros(5)] for r in separate]))

    fit = minimize(value, np.zeros(6), jac=gradient, method="SLSQP", bounds=[(0., .5)]*5+[(0., .05)],
                   constraints={"type": "ineq", "fun": constraint, "jac": jac},
                   options={"maxiter": 350, "ftol": 1e-11})
    core.write(path, {"identity": identity(), "weights": fit.x[:-1].tolist(), "fit_origins": core.FIT,
        "fit_success": bool(fit.success and constraint(fit.x).min() >= -1e-8), "status": str(fit.message),
        "min_pooled_fit_gain_fraction": float(fit.x[-1]), "1439_truth_or_legacy_scores_loaded": False})
    print(core.read(path), flush=True)


def forecast(cases, weights, name):
    rows, predictions = {}, {}
    for origin, c in cases.items():
        p = c["p"]
        q = p+(columns(p, teacher(origin))@weights).reshape(p.shape)
        assert np.isfinite(q).all() and np.max(abs(np.log(q/p))) <= core.BOUND+1e-8
        predictions[f"{name}_{origin}"] = q
        rows[str(origin)] = core.compare(c["y"], p, q)
    pooled = core.compare(np.concatenate([c["y"] for c in cases.values()]),
        np.concatenate([c["p"] for c in cases.values()]), np.concatenate(list(predictions.values())))
    return {"windows": rows, "pooled": pooled}, predictions


def evaluate():
    path = HERE/"selection.json"
    lock = core.read(path)
    if lock["identity"] != identity():
        raise ValueError("Cisco fit identity changed")
    weights = np.asarray(lock["weights"])
    assert (weights >= 0).all() and weights.sum() <= .5+1e-8
    # This gate must run before any1439/legacy load, including on direct evaluate.
    fit_cases = previous.load_cases(core.FIT)
    fit, predictions = forecast(fit_cases, weights, "weekday_probability")
    fit_ok = bool(lock["fit_success"] and min(fit["pooled"]["gain_pct"]) >= .1-1e-8 and
                  all(min(w["gain_pct"]) >= -1.-1e-8 for w in fit["windows"].values()))
    report = {"selection_sha256": core.sha(path), "fit": fit, "gates": {"fit_pooled": fit_ok},
        "stopped_before_diagnostic": not fit_ok, "1439_scored": False, "legacy_scored": False,
        "sunday_development_or_reserve_scored": False, "offline_gate_passed": False,
        "accepted_improvement_count": 0, "pending_three_reviews": True, "formal_csv": None,
        "official_submission": False, "official_five_percent_verified": False}
    if fit_ok:
        cases = previous.load_cases(core.ORIGINS)
        main, predictions = forecast(cases, weights, "weekday_probability")
        legacy = {}
        for name, frames in previous.fixed_legacy.load(core.ORIGINS).items():
            adjusted = {o:dict(cases[o], p=p) for o,p in frames.items()}
            legacy[name], current = forecast(adjusted, weights, name)
            predictions.update(current)
        friday_ok = min(main["windows"]["1439"]["gain_pct"]) >= .05
        pooled_ok = min(main["pooled"]["gain_pct"]) >= .05
        legacy_ok = all(min(row["pooled"]["gain_pct"]) >= -1e-8 and
                        all(min(w["gain_pct"]) >= -1.-1e-8 for w in row["windows"].values()) for row in legacy.values())
        report.update(weekday_proxy=main, legacy_stress_not_sealed_sunday=legacy, **{"1439_scored": True, "legacy_scored": True})
        report["gates"].update({"1439": bool(friday_ok), "pooled": bool(pooled_ok), "legacy": bool(legacy_ok)})
        report["offline_gate_passed"] = bool(friday_ok and pooled_ok and legacy_ok)
    np.savez_compressed(HERE/"predictions.npz", **predictions)
    report["prediction_sha256"] = core.sha(HERE/"predictions.npz")
    core.write(HERE/"evaluation.json", report)
    print(core.json.dumps({"gates": report["gates"], "fit": fit, "1439_scored": report["1439_scored"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    args = parser.parse_args()
    {"select": select, "evaluate": evaluate}[args.stage]()
