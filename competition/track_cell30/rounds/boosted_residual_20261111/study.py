"""Fit five bounded boosted-tree directions and evaluate after freezing."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import fixed_legacy


core = fixed_legacy.core
HERE = Path(__file__).resolve().parent
PRIOR = fixed_legacy.PRIOR


def load_cases(origins):
    path = PRIOR/"weekday_proxies.npz"
    assert core.sha(path) == core.read(path.with_suffix(".json"))["sha256"]
    with np.load(path, allow_pickle=False) as data:
        return {o: {k: data[f"{o}_{k}"].copy() for k in ("p", "y", "minutes")} for o in origins}


def teacher(origin):
    out = []
    for seed in (1903, 42):
        path = HERE/"trained"/f"{origin}_s{seed}.npz"
        info = core.read(path.with_suffix(".json"))
        assert info["input_sha256"] == core.sha(PRIOR/"teacher_inputs"/f"{origin}.npz")
        assert info["forecast_sha256"] == core.sha(path)
        assert info["script_sha256"] == core.sha(HERE/"train_trees.py")
        assert info["plan_sha256"] == core.sha(HERE/"PLAN.json")
        with np.load(path, allow_pickle=False) as data:
            out.append(data["cell30"].copy())
    return np.stack(out)


def columns(p, teachers):
    ramp = lambda value, lo, hi: np.clip((value-lo)/(hi-lo), 0., 1.)
    low = 1-ramp(p, 2e5, 6e5)
    middle = ramp(p, 2e5, 5e5)*(1-ramp(p, 9e5, 1.5e6))
    high = ramp(p, 7e5, 1.5e6)
    d = teachers-p[None, None]
    agree = d[0]*d[1] > 0
    delta = np.clip(d.mean(axis=0), -.18*p, .18*p)*agree
    delta[2] *= low
    delta[3] *= middle
    delta[4] *= high
    return delta.reshape(5, -1).T


class Risk(core.Risk):
    def __init__(self, case, teachers):
        super().__init__(case)
        self.d = columns(case["p"], teachers)

    def evaluate(self, beta):
        e = self.p+self.d@beta-self.y
        rms = np.sqrt(np.mean(e**2))
        val = np.insert(self.abs_weights@abs(e), 1, rms/self.ref[1])-1
        jac = np.insert((self.abs_weights*np.sign(e))@self.d, 1,
                        e@self.d/(len(e)*rms*self.ref[1]), axis=0)
        return val, jac


def identity():
    return {"method": core.sha(Path(__file__)), "training": core.sha(HERE/"train_trees.py"),
            "plan": core.sha(HERE/"PLAN.json"), "core": core.sha(PRIOR/"residual.py"),
            "fit_teachers": {f"{o}_{s}": core.sha(HERE/"trained"/f"{o}_s{s}.npz") for o in core.FIT for s in (1903, 42)},
            "proxy": core.sha(PRIOR/"weekday_proxies.npz")}


def select():
    path = HERE/"selection.json"
    if path.exists():
        raise FileExistsError(path)
    cases = load_cases(core.FIT)
    risks = [Risk(cases[o], teacher(o)) for o in core.FIT]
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
        raise ValueError("Frozen tree correction changed")
    beta = np.asarray(lock["weights"])
    assert (beta >= 0).all() and beta.sum() <= .5+1e-8
    cases = load_cases(core.ORIGINS)
    teachers = {o: teacher(o) for o in core.ORIGINS}
    refs = fixed_legacy.load(core.ORIGINS) | {"weekday_probability": {o:c["p"] for o,c in cases.items()}}
    rows, predictions = {}, {}
    for name, frames in refs.items():
        rows[name] = {}
        for o,p in frames.items():
            q = p+(columns(p, teachers[o])@beta).reshape(p.shape)
            assert np.isfinite(q).all() and np.max(abs(np.log(q/p))) <= core.BOUND+1e-8
            rows[name][str(o)] = core.compare(cases[o]["y"], p, q)
            predictions[f"{name}_{o}"] = q
    main = rows.pop("weekday_probability")
    passed = bool(lock["fit_success"] and all(min(v["gain_pct"]) >= .01 for v in main.values())
                  and all(min(v["gain_pct"]) >= -1e-8 for rs in rows.values() for v in rs.values()))
    np.savez_compressed(HERE/"predictions.npz", **predictions)
    report = {"selection_sha256": core.sha(path), "prediction_sha256": core.sha(HERE/"predictions.npz"),
              "weekday_proxy": main, "legacy_stress_not_sealed_sunday": rows, "offline_gate_passed": passed,
              "accepted_improvement_count": 0, "pending_three_reviews": True,
              "formal_csv": None, "official_submission": False, "official_five_percent_verified": False,
              "sunday_development_or_reserve_scored": False}
    core.write(HERE/"evaluation.json", report)
    print(core.json.dumps({"gate": passed, "weekday": main}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    args = parser.parse_args()
    {"select": select, "evaluate": evaluate}[args.stage]()
