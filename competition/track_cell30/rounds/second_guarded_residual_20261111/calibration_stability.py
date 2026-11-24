"""Joint cross-proxy calibration and slight smoothing with an eight-percent bound."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

import residual as core


HERE = Path(__file__).resolve().parent
REGISTRY = {"R65": ("round65_cell30_seven_family_grand_pareto_20261104", "causal_selected"),
            "R81": ("round81_cell30_eight_phase_harmonic_bayes_20261104", "c30_r81_eight_phase_ultra_mae_rmse"),
            "R83": ("round83_cell30_sunday16h_upweighted_20261105", "c30_r83_sunday16h_peak_mae_rmse")}


def proxies(cases):
    out = {"weekday_probability": {o: c["p"] for o, c in cases.items()}, "Frozen": core.frozen_proxies()}
    for name, (directory, stem) in REGISTRY.items():
        out[name] = {o: np.load(core.ROOT/directory/"predictions"/str(o)/f"{stem}.npy", allow_pickle=False)
                     for o in core.ORIGINS}
    return out


def columns(p, minutes):
    shared = (core.basis(p, minutes)*p[..., None]).reshape(-1, 9)
    t = np.arange(len(p))
    shape = (p[np.clip(t+1, 0, len(p)-1)]-p, p[np.clip(t-1, 0, len(p)-1)]-p,
             gaussian_filter1d(p, sigma=2., axis=0, mode="nearest")-p)
    shape = np.asarray([np.clip(d, -.18*p, .18*p) for d in shape]).reshape(3, -1).T
    return np.column_stack((shared, -shared, shape))


class Risk(core.Risk):
    def __init__(self, y, p, minutes):
        super().__init__({"y": y, "p": p, "minutes": minutes})
        self.d = columns(p, minutes)

    def evaluate(self, beta):
        e = self.p+self.d@beta-self.y
        rms = np.sqrt(np.mean(e**2))
        val = np.insert(self.abs_weights@abs(e), 1, rms/self.ref[1])-1
        jac = np.insert((self.abs_weights*np.sign(e))@self.d, 1,
                        e@self.d/(len(e)*rms*self.ref[1]), axis=0)
        return val, jac


def identity(refs):
    return {"source": core.sha(Path(__file__)), "core": core.sha(HERE/"residual.py"),
            "plan": core.sha(HERE/"TRIAL05_PLAN.json"), "proxy_file": core.sha(HERE/"weekday_proxies.npz"),
            "fixed_prediction_arrays": {name: {str(o): core.hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
                                               for o, p in predictions.items()} for name, predictions in refs.items()}}


def select():
    path = HERE/"trial05_selection.json"
    if path.exists():
        raise FileExistsError(path)
    cases = core.load()
    refs = proxies(cases)
    risks = [Risk(cases[o]["y"], frames[o], cases[o]["minutes"]) for frames in refs.values() for o in core.FIT]
    utility = np.array([.3, .3, .1, .15, .15])
    scale = np.r_[np.full(18, .035), np.full(3, .25)]

    def value(v):
        return -v[-1]+.2*np.mean([utility@r.evaluate(v[:-1])[0] for r in risks])+.0003*np.sum((v[:-1]/scale)**2)

    def gradient(v):
        return np.r_[.2*np.mean([utility@r.evaluate(v[:-1])[1] for r in risks], axis=0)+.0006*v[:-1]/scale**2, -1.]

    def constraint(v):
        return np.r_[.035-v[:18].sum(), .25-v[18:21].sum(), *[-r.evaluate(v[:-1])[0]-v[-1] for r in risks]]

    def jac(v):
        return np.vstack((np.r_[-np.ones(18), np.zeros(4)], np.r_[np.zeros(18), -np.ones(3), 0.],
                          *[np.c_[-r.evaluate(v[:-1])[1], -np.ones(5)] for r in risks]))

    sol = minimize(value, np.zeros(22), jac=gradient, method="SLSQP", bounds=[(0., .035)]*18+[(0., .25)]*3+[(0., .05)],
                   constraints={"type": "ineq", "fun": constraint, "jac": jac},
                   options={"maxiter": 400, "ftol": 1e-11})
    core.write(path, {"identity": identity(refs), "coefficients": sol.x[:-1].tolist(), "fit_origins": core.FIT,
                      "fit_success": bool(sol.success and constraint(sol.x).min() >= -1e-8),
                      "status": str(sol.message), "min_fit_gain_fraction": float(sol.x[-1]),
                      "1439_risks_in_fit": False})
    print(core.json.dumps({k:v for k,v in core.read(path).items() if k != "identity"}), flush=True)


def evaluate():
    path = HERE/"trial05_selection.json"
    lock = core.read(path)
    cases = core.load()
    refs = proxies(cases)
    if lock["identity"] != identity(refs):
        raise ValueError("Frozen joint calibration changed")
    beta = np.asarray(lock["coefficients"])
    if (beta < 0).any() or beta[:18].sum() > .035+1e-8 or beta[18:].sum() > .25+1e-8:
        raise ValueError("Invalid joint correction bounds")
    predictions, records = {}, {}
    for name, frames in refs.items():
        records[name] = {}
        for o, p in frames.items():
            q = p+(columns(p, cases[o]["minutes"])@beta).reshape(p.shape)
            assert np.max(abs(q/p-1)) <= .08+1e-8
            records[name][str(o)] = core.compare(cases[o]["y"], p, q)
            predictions[f"{name}_{o}"] = q
    main = records.pop("weekday_probability")
    passed = bool(lock["fit_success"] and all(min(v["gain_pct"]) >= .01 for v in main.values())
                  and all(min(v["gain_pct"]) >= -1e-8 for rs in records.values() for v in rs.values()))
    np.savez_compressed(HERE/"trial05_predictions.npz", **predictions)
    report = {"selection_sha256": core.sha(path), "predictions_sha256": core.sha(HERE/"trial05_predictions.npz"),
              "weekday_proxy": main, "legacy_stress_not_sealed_sunday": records, "offline_gate_passed": passed,
              "accepted_improvement_count": 0, "pending_three_reviews": True, "formal_csv": None,
              "official_submission": False, "official_five_percent_verified": False,
              "sunday_development_or_reserve_scored": False}
    core.write(HERE/"trial05_evaluation.json", report)
    print(core.json.dumps({"gate": passed, "weekday": main}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    args = parser.parse_args()
    {"select": select, "evaluate": evaluate}[args.stage]()
