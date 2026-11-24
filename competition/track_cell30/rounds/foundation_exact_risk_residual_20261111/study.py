"""Freeze a small blend of causal foundation-conditioned risk teachers."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import train


HERE = Path(__file__).resolve().parent
core = train.core
spec = importlib.util.spec_from_file_location("bounded_boosted_study", train.SHARED/"study.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)


def teacher(origin):
    forecasts = []
    env = core.read(HERE/"trained/environment.json")
    assert env["script_sha256"] == core.sha(HERE/"train.py")
    assert env["clock_source_sha256"] == core.sha(Path(train.clock.__file__))
    for seed in (1903, 42):
        file = HERE/"trained"/f"{origin}_s{seed}.npz"
        meta = core.read(file.with_suffix(".json"))
        assert meta["forecast_sha256"] == core.sha(file)
        assert meta["script_sha256"] == core.sha(HERE/"train.py")
        assert meta["plan_sha256"] == core.sha(HERE/"PLAN.json")
        assert meta["bank_sha256"] == core.sha(train.BANK) and meta["weekday_sha256"] == core.sha(train.WEEKDAY)
        assert meta["max_training_label_weekday"] < origin-290
        with np.load(file, allow_pickle=False) as data:
            forecasts.append(data["cell30"].copy())
    return np.stack(forecasts)


def identity():
    return {"method": core.sha(Path(__file__)), "training": core.sha(HERE/"train.py"),
            "plan": core.sha(HERE/"PLAN.json"), "parent_blend": core.sha(train.SHARED/"study.py"),
            "parent_core": core.sha(core.HERE/"residual.py"),
            "fit_teachers": {f"{o}_{s}": core.sha(HERE/"trained"/f"{o}_s{s}.npz") for o in core.FIT for s in (1903, 42)},
            "proxy": core.sha(core.HERE/"weekday_proxies.npz")}


def select():
    path = HERE/"selection.json"
    if path.exists():
        raise FileExistsError(path)
    cases = previous.load_cases(core.FIT)
    risks = [previous.Risk(cases[o], teacher(o)) for o in core.FIT]
    utility = np.array([.3, .3, .1, .15, .15])

    def value(v):
        return -v[-1]+.2*np.mean([utility@r.evaluate(v[:-1])[0] for r in risks])+.003*np.sum(v[:-1]**2)

    def gradient(v):
        return np.r_[.2*np.mean([utility@r.evaluate(v[:-1])[1] for r in risks], axis=0)+.006*v[:-1], -1.]

    def constraint(v):
        return np.r_[.5-v[:-1].sum(), *[-r.evaluate(v[:-1])[0]-v[-1] for r in risks]]

    def jac(v):
        return np.vstack((np.r_[-np.ones(5), 0.], *[np.c_[-r.evaluate(v[:-1])[1], -np.ones(5)] for r in risks]))

    fit = minimize(value, np.zeros(6), jac=gradient, method="SLSQP", bounds=[(0., .5)]*5+[(0., .05)],
                   constraints={"type": "ineq", "fun": constraint, "jac": jac},
                   options={"maxiter": 350, "ftol": 1e-11})
    core.write(path, {"identity": identity(), "fit_origins": core.FIT, "weights": fit.x[:-1].tolist(),
                      "fit_success": bool(fit.success and constraint(fit.x).min() >= -1e-8),
                      "status": str(fit.message), "min_fit_gain_fraction": float(fit.x[-1]),
                      "diagnostic_truth_or_legacy_score_loaded": False})
    print(core.read(path), flush=True)


def evaluate():
    path = HERE/"selection.json"
    lock = core.read(path)
    if lock["identity"] != identity():
        raise ValueError("Frozen foundation teacher blend changed")
    beta = np.asarray(lock["weights"])
    assert (beta >= 0).all() and beta.sum() <= .5+1e-8
    cases = previous.load_cases(core.ORIGINS)
    teachers = {o:teacher(o) for o in core.ORIGINS}
    refs = train.fixed_legacy.load(core.ORIGINS) | {"weekday_probability": {o:c["p"] for o,c in cases.items()}}
    rows, predictions = {}, {}
    for name, frames in refs.items():
        rows[name] = {}
        for o,p in frames.items():
            q = p+(previous.columns(p, teachers[o])@beta).reshape(p.shape)
            assert np.isfinite(q).all() and np.max(abs(np.log(q/p))) <= core.BOUND+1e-8
            rows[name][str(o)] = core.compare(cases[o]["y"], p, q)
            predictions[f"{name}_{o}"] = q
    main = rows.pop("weekday_probability")
    passed = bool(lock["fit_success"] and all(min(v["gain_pct"]) >= .01 for v in main.values())
                  and all(min(v["gain_pct"]) >= -1e-8 for rs in rows.values() for v in rs.values()))
    np.savez_compressed(HERE/"predictions.npz", **predictions)
    core.write(HERE/"evaluation.json", {"selection_sha256": core.sha(path),
         "prediction_sha256": core.sha(HERE/"predictions.npz"), "weekday_proxy": main,
         "legacy_stress_not_sealed_sunday": rows, "offline_gate_passed": passed,
         "accepted_improvement_count": 0, "pending_three_reviews": True, "formal_csv": None,
         "official_submission": False, "official_five_percent_verified": False,
         "sunday_development_or_reserve_scored": False})
    print(core.json.dumps({"gate": passed, "weekday": main}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    args = parser.parse_args()
    {"select": select, "evaluate": evaluate}[args.stage]()
