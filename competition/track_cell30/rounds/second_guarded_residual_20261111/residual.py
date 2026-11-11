"""Low-dimensional bounded correction; weekday fitting, explicit proxy transfer."""

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = HERE.parent / "probability_night_peak_weekday_20261109"
FROZEN = HERE / "references/frozen"
METRICS = ("MAE", "RMSE", "MAPE", "MAPE_ge_300000", "MAPE_ge_1000000")
ORIGINS = (861, 1150, 1439)
FIT = ORIGINS[:2]
BOUND = np.log(1.10)
BASE_SHA = "22c197a4ec2404bfd94e8bd6fd55cdebe80af8bf792f45ffcb9daa3debb08862"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scores(y, p):
    e = np.abs(p - y)
    return np.array([e.mean(), np.sqrt(np.mean(e**2)),
                     *[100 * np.mean(e[m] / y[m]) for m in (y > 0, y >= 3e5, y >= 1e6)]])


def prepare():
    """Rebuild only weekday-origin predictions; no Sunday labels in the cache."""
    file = HERE / "weekday_proxies.npz"
    if file.exists():
        raise FileExistsError(file)
    sys.path.insert(0, str(PRIOR))
    import peak
    history, _ = peak.flow.incumbent.load((peak.base.EARLY, *peak.base.ORIGINS))
    lock = peak.baseline_lock()
    packed = {}
    for original, weekday in zip(ORIGINS, peak.base.ORIGINS):
        w = history[weekday]
        c = peak.assemble(w, history, lock)
        packed[f"{original}_p"] = c.probability
        packed[f"{original}_y"] = w.truth
        packed[f"{original}_minutes"] = w.snapshot["minutes"]
        assert peak.base.phase.ALIGNED_CELL30[weekday] == original
    np.savez_compressed(file, **packed)
    write(file.with_suffix(".json"), {
        "sha256": sha(file), "baseline": "weekday_only_probability_shrunk",
        "origins": ORIGINS, "sunday_labels": "not_present",
        "sources": {"prepare_script": sha(Path(__file__)), "probability_lock": lock["sha256"],
                    "probability_method": peak.flow.source_hash()},
        "source_metrics": {str(o): scores(packed[f"{o}_y"], packed[f"{o}_p"]).tolist() for o in ORIGINS}})
    print("Prepared weekday-only proxies", file.stat().st_size, flush=True)


def load():
    path = HERE / "weekday_proxies.npz"
    info = read(path.with_suffix(".json"))
    if sha(path) != info["sha256"]:
        raise ValueError("Weekday proxy changed")
    with np.load(path, allow_pickle=False) as data:
        return {o: {k: data[f"{o}_{k}"].copy() for k in ("p", "y", "minutes")} for o in ORIGINS}


def basis(p, minutes):
    """Nine smooth, shared coefficients; no Cell IDs or target-derived gates."""
    phi = 2 * np.pi * np.asarray(minutes)[:, None] / 1440.
    logp = np.log(np.maximum(p, 1.))
    low = 1 / (1 + np.exp(np.clip((logp - np.log(3e5)) / .45, -30, 30)))
    high = 1 / (1 + np.exp(np.clip((np.log(1.5e6) - logp) / .45, -30, 30)))
    early = np.exp(-.5 * (((np.asarray(minutes)[:, None] - 360 + 720) % 1440 - 720) / 100.)**2)
    fields = [np.ones_like(p), np.sin(phi), np.cos(phi), np.sin(2*phi), np.cos(2*phi),
              low, high, early, early * low]
    return np.stack([np.broadcast_to(f, p.shape) for f in fields], axis=-1)


def prediction(p, minutes, beta):
    ratio = np.clip(basis(p, minutes) @ beta, -BOUND, BOUND)
    return p * np.exp(ratio)


class Risk:
    def __init__(self, case):
        self.y = case["y"].ravel()
        self.p = case["p"].ravel()
        self.x = basis(case["p"], case["minutes"]).reshape(-1, 9)
        self.ref = scores(case["y"], case["p"])
        self.abs_weights = np.zeros((4, len(self.y)))
        self.abs_weights[0] = 1 / (len(self.y) * self.ref[0])
        for k, mask in enumerate((self.y > 0, self.y >= 3e5, self.y >= 1e6), 1):
            self.abs_weights[k, mask] = 100 / (mask.sum() * self.y[mask] * self.ref[k+1])

    def evaluate(self, beta):
        raw = self.x @ beta
        q = self.p * np.exp(np.clip(raw, -BOUND, BOUND))
        err = q - self.y
        dq = (q * (np.abs(raw) < BOUND))[:, None] * self.x
        rms = np.sqrt(np.mean(err**2))
        val = np.insert(self.abs_weights @ np.abs(err), 1, rms / self.ref[1]) - 1
        grad = np.insert((self.abs_weights * np.sign(err)) @ dq, 1,
                         err @ dq / (len(err) * rms * self.ref[1]), axis=0)
        return val, grad


def select():
    path = HERE / "trial01_selection.json"
    if path.exists():
        raise FileExistsError(path)
    cases = load()
    risks = [Risk(cases[o]) for o in FIT]
    utility = np.array([.3, .3, .1, .15, .15])

    def objective(v):
        return -v[-1] + .2 * np.mean([utility @ r.evaluate(v[:-1])[0] for r in risks]) + 2 * (v[:-1] @ v[:-1])

    def gradient(v):
        return np.r_[.2 * np.mean([utility @ r.evaluate(v[:-1])[1] for r in risks], axis=0) + 4*v[:-1], -1.]

    def constraint(v):
        return np.concatenate([-r.evaluate(v[:-1])[0] - v[-1] for r in risks])

    def jac(v):
        return np.vstack([np.c_[-r.evaluate(v[:-1])[1], -np.ones(5)] for r in risks])

    fit = minimize(objective, np.zeros(10), jac=gradient, method="SLSQP",
                   bounds=[(-.04, .04)] * 9 + [(0., .05)],
                   constraints={"type": "ineq", "fun": constraint, "jac": jac},
                   options={"ftol": 1e-11, "maxiter": 350})
    write(path, {"method": "smooth_clock_flow_log_ratio", "source_sha256": sha(Path(__file__)),
                 "plan_sha256": sha(HERE / "PLAN.json"), "data_sha256": sha(HERE / "weekday_proxies.npz"),
                 "fit_origins": FIT, "diagnostic_origin": 1439, "beta": fit.x[:-1].tolist(),
                 "fit_success": bool(fit.success and constraint(fit.x).min() >= -1e-8),
                 "fit_status": str(fit.message), "min_fit_gain_fraction": float(fit.x[-1]),
                 "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                 "pandas": pd.__version__, "scipy": scipy.__version__}})
    print(read(path), flush=True)


def frozen_proxies():
    spec = importlib.util.spec_from_file_location("frozen_replay", FROZEN / "replay_overall.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # These legacy artifacts may incorporate Sunday; use only as labeled stress tests.
    module.verify(FROZEN)
    y = pd.read_csv(FROZEN / "cell_30_train.csv").iloc[:, 1:].to_numpy(float)
    dev = read(FROZEN / "selection/development_parameters.json")
    fitted = {o: dev[str(o)]["flow"] for o in FIT}
    fitted[1439] = read(FROZEN / "selection/locked_parameters.json")["flow"]
    out = {}
    for o in ORIGINS:
        with np.load(FROZEN / f"origins/{o}.npz", allow_pickle=False) as d:
            out[o] = module.reproduce(d["reference"], d["quantiles"], fitted[o], 1.5*y[:o].max(0))
    return out


def compare(y, old, new):
    a, b = scores(y, old), scores(y, new)
    return {"before": a.tolist(), "after": b.tolist(), "gain_pct": (100 * (1-b/a)).tolist()}


def evaluate():
    path = HERE / "trial01_selection.json"
    lock = read(path)
    if (lock["source_sha256"] != sha(Path(__file__)) or lock["plan_sha256"] != sha(HERE / "PLAN.json")
            or lock["data_sha256"] != sha(HERE / "weekday_proxies.npz")):
        raise ValueError("Frozen selection identity changed")
    cases, beta = load(), np.array(lock["beta"])
    records, forecasts = {}, {}
    for o, c in cases.items():
        p = prediction(c["p"], c["minutes"], beta)
        forecasts[str(o)] = p
        records[str(o)] = compare(c["y"], c["p"], p)
    stress = {"Frozen": frozen_proxies()}
    registry = {"R65": ("round65_cell30_seven_family_grand_pareto_20261104", "causal_selected"),
                "R81": ("round81_cell30_eight_phase_harmonic_bayes_20261104", "c30_r81_eight_phase_ultra_mae_rmse"),
                "R83": ("round83_cell30_sunday16h_upweighted_20261105", "c30_r83_sunday16h_peak_mae_rmse")}
    for name, (directory, stem) in registry.items():
        stress[name] = {o: np.load(ROOT / directory / "predictions" / str(o) / f"{stem}.npy", allow_pickle=False)
                        for o in ORIGINS}
    stress_scores = {name: {str(o): compare(cases[o]["y"], p, prediction(p, cases[o]["minutes"], beta))
                           for o, p in ps.items()} for name, ps in stress.items()}
    offline = bool(lock["fit_success"] and all(min(r["gain_pct"]) >= .01 for r in records.values())
                   and all(min(r["gain_pct"]) >= -1e-8 for rows in stress_scores.values() for r in rows.values()))
    np.savez_compressed(HERE / "trial01_predictions.npz", **forecasts)
    report = {"selection_sha256": sha(path), "prediction_sha256": sha(HERE / "trial01_predictions.npz"),
              "weekday_proxy": records, "legacy_stress_not_sealed_sunday": stress_scores,
              "offline_gate_passed": offline, "accepted_improvement_count": 0,
              "pending_three_reviews": True, "formal_csv": None, "official_submission": False,
              "sunday_development_or_reserve_scored": False,
              "official_five_percent_verified": False}
    write(HERE / "trial01_evaluation.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "select", "evaluate"))
    stage = parser.parse_args().stage
    {"prepare": prepare, "select": select, "evaluate": evaluate}[stage]()
