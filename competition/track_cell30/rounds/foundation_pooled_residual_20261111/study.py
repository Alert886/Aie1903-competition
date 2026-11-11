"""Controlled pooled-risk refit using already frozen foundation teachers."""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"foundation_exact_risk_residual_20261111"
sys.path.insert(0, str(PRIOR))
spec = importlib.util.spec_from_file_location("exact_risk_study", PRIOR/"study.py")
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
core = parent.core


def merged(cases, origins):
    return {k:np.concatenate([cases[o][k] for o in origins], axis=0) for k in ("p", "y", "minutes")}


def identity():
    return {"source": core.sha(Path(__file__)), "plan": core.sha(HERE/"PLAN.json"), "parent": parent.identity()}


def select():
    path = HERE/"selection.json"
    if path.exists():
        raise FileExistsError(path)
    cases = parent.previous.load_cases(core.FIT)
    teachers = {o:parent.teacher(o) for o in core.FIT}
    risk = parent.previous.Risk(merged(cases, core.FIT), np.concatenate([teachers[o] for o in core.FIT], axis=2))
    separate = [parent.previous.Risk(cases[o], teachers[o]) for o in core.FIT]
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
                     "fit_success": bool(fit.success and constraint(fit.x).min() >= -1e-8),
                     "status": str(fit.message), "min_pooled_fit_gain_fraction": float(fit.x[-1]),
                     "1439_truth_or_legacy_scores_loaded": False})
    print(core.read(path), flush=True)


def evaluate():
    path = HERE/"selection.json"
    lock = core.read(path)
    if lock["identity"] != identity():
        raise ValueError("Pooled selection changed")
    beta = np.asarray(lock["weights"])
    assert (beta >= 0).all() and beta.sum() <= .5+1e-8
    cases = parent.previous.load_cases(core.ORIGINS)
    teachers = {o:parent.teacher(o) for o in core.ORIGINS}
    refs = parent.train.fixed_legacy.load(core.ORIGINS)|{"weekday_probability": {o:c["p"] for o,c in cases.items()}}
    rows, predictions = {}, {}
    for name, frames in refs.items():
        current, yy, old, new = {}, [], [], []
        for o, p in frames.items():
            q = p+(parent.previous.columns(p, teachers[o])@beta).reshape(p.shape)
            assert np.max(abs(np.log(q/p))) <= core.BOUND+1e-8
            current[str(o)] = core.compare(cases[o]["y"], p, q)
            yy.append(cases[o]["y"]);old.append(p);new.append(q)
            predictions[f"{name}_{o}"] = q
        pooled = core.compare(np.concatenate(yy), np.concatenate(old), np.concatenate(new))
        fit_pooled = core.compare(np.concatenate(yy[:2]), np.concatenate(old[:2]), np.concatenate(new[:2]))
        rows[name] = {"windows": current, "pooled": pooled, "fit_pooled": fit_pooled}
    main = rows.pop("weekday_probability")
    fit_ok = min(main["fit_pooled"]["gain_pct"]) >= .1-1e-8
    friday_ok = min(main["windows"]["1439"]["gain_pct"]) >= .05
    pooled_ok = min(main["pooled"]["gain_pct"]) >= .05
    fit_regression_ok = all(min(main["windows"][str(o)]["gain_pct"]) >= -1.-1e-8 for o in core.FIT)
    legacy_ok = all(min(r["pooled"]["gain_pct"]) >= -1e-8 and
                    all(min(w["gain_pct"]) >= -1.-1e-8 for w in r["windows"].values()) for r in rows.values())
    passed = bool(lock["fit_success"] and fit_ok and friday_ok and pooled_ok and fit_regression_ok and legacy_ok)
    np.savez_compressed(HERE/"predictions.npz", **predictions)
    report = {"selection_sha256": core.sha(path), "prediction_sha256": core.sha(HERE/"predictions.npz"),
              "weekday_proxy": main, "legacy_stress_not_sealed_sunday": rows,
              "gates": {"fit_pooled": bool(fit_ok), "1439": bool(friday_ok), "three_window_pooled": bool(pooled_ok),
                        "fit_regression_limit": bool(fit_regression_ok), "legacy": bool(legacy_ok)},
              "offline_gate_passed": passed, "accepted_improvement_count": 0, "pending_three_reviews": True,
              "formal_csv": None, "official_submission": False, "official_five_percent_verified": False,
              "sunday_development_or_reserve_scored": False, "new_teacher_training": False}
    core.write(HERE/"evaluation.json", report)
    print(core.json.dumps({"gates": report["gates"], "weekday": main}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    args = parser.parse_args()
    {"select": select, "evaluate": evaluate}[args.stage]()
