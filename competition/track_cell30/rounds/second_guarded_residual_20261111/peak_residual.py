"""Bounded peak level/timing directions from existing weekday-only quantiles."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import residual as core


HERE = Path(__file__).resolve().parent
BANK = HERE.parent/"eight_phase_sealed_20261109/inputs/weekday_bank.npz"
FAMILIES = ("chronos_raw", "chronos_log", "times_raw", "times_asinh", "toto_raw", "toto_asinh", "toto_log")
NAMES = ("peak_q80_up", "peak_q90_up", "peak_q50_down", "night_advance", "night_delay",
         "low_q25_down", "middle_q50", "low_profile")


def columns(p, minutes, quantiles):
    quantiles = np.asarray(quantiles)
    q25, q50, q80, q90 = [np.median(quantiles[:, i], axis=0) for i in (2, 4, 7, 8)]
    ramp = lambda x, lo, hi: np.clip((x-lo)/(hi-lo), 0., 1.)
    low = 1-ramp(p, 1.2e5, 4.5e5)
    high = ramp(p, 1.3e6, 3e6)
    middle = ramp(p, 2.2e5, 5e5)*(1-ramp(p, 8e5, 1.6e6))
    up = np.mean(quantiles[:, 7] > p, axis=0) >= 5/7
    down = np.mean(quantiles[:, 4] < p, axis=0) >= 5/7
    clock = (np.asarray(minutes)[:, None]-1320) % 1440
    night = ramp(clock, 0., 15.)*(1-ramp(clock, 165., 180.))
    t = np.arange(len(p))
    advance = p[np.clip(t+3, 0, len(p)-1)]-p
    delay = p[np.clip(t-3, 0, len(p)-1)]-p
    # A time shift remains a forecast-derived feature; it never indexes target labels.
    pieces = (high*up*np.maximum(q80-p, 0.), high*up*np.maximum(q90-p, 0.),
              high*down*np.minimum(q50-p, 0.), night*high*advance, night*high*delay,
              low*np.minimum(q25-p, 0.), middle*(q50-p), low*(quantiles.mean(axis=(0, 1))-p))
    return np.asarray([np.clip(x, -.18*p, .18*p) for x in pieces]).reshape(8, -1).T


def quantiles():
    with np.load(BANK, allow_pickle=False) as bank:
        return {o: np.stack([bank[f"{o-290}_{family}"].astype(float) for family in FAMILIES]) for o in core.ORIGINS}


class Risk(core.Risk):
    def __init__(self, case, q):
        super().__init__(case)
        self.d = columns(case["p"], case["minutes"], q)

    def evaluate(self, beta):
        e = self.p+self.d@beta-self.y
        rms = np.sqrt(np.mean(e**2))
        val = np.insert(self.abs_weights@abs(e), 1, rms/self.ref[1])-1
        jac = np.insert((self.abs_weights*np.sign(e))@self.d, 1,
                        e@self.d/(len(e)*rms*self.ref[1]), axis=0)
        return val, jac


def identity():
    return {"method": core.sha(Path(__file__)), "core": core.sha(HERE/"residual.py"),
            "plan": core.sha(HERE/"TRIAL04_PLAN.json"), "bank": core.sha(BANK),
            "proxy": core.sha(HERE/"weekday_proxies.npz")}


def select():
    path = HERE/"trial04_selection.json"
    if path.exists():
        raise FileExistsError(path)
    cases, qs = core.load(), quantiles()
    risks = [Risk(cases[o], qs[o]) for o in core.FIT]
    utility = np.array([.3, .3, .1, .15, .15])

    def value(v):
        return -v[-1]+.2*np.mean([utility@r.evaluate(v[:-1])[0] for r in risks])+.003*np.sum(v[:-1]**2)

    def gradient(v):
        return np.r_[.2*np.mean([utility@r.evaluate(v[:-1])[1] for r in risks], axis=0)+.006*v[:-1], -1.]

    def constraint(v):
        return np.r_[.5-v[:-1].sum(), *[-r.evaluate(v[:-1])[0]-v[-1] for r in risks]]

    def jac(v):
        return np.vstack((np.r_[-np.ones(8), 0.], *[np.c_[-r.evaluate(v[:-1])[1], -np.ones(5)] for r in risks]))

    sol = minimize(value, np.zeros(9), jac=gradient, method="SLSQP", bounds=[(0., .5)]*8+[(0., .05)],
                   constraints={"type": "ineq", "fun": constraint, "jac": jac},
                   options={"maxiter": 350, "ftol": 1e-11})
    core.write(path, {"identity": identity(), "names": NAMES, "weights": sol.x[:-1].tolist(),
                      "fit_origins": core.FIT, "fit_success": bool(sol.success and constraint(sol.x).min() >= -1e-8),
                      "status": str(sol.message), "min_fit_gain_fraction": float(sol.x[-1]),
                      "diagnostic_origin_not_in_objective": 1439})
    print(core.read(path), flush=True)


def evaluate():
    path = HERE/"trial04_selection.json"
    lock = core.read(path)
    if lock["identity"] != identity():
        raise ValueError("Frozen peak selection changed")
    beta, cases, qs = np.asarray(lock["weights"]), core.load(), quantiles()
    if (beta < 0).any() or beta.sum() > .5+1e-8:
        raise ValueError("Invalid weights")
    def predict(o, p):
        q = p+(columns(p, cases[o]["minutes"], qs[o])@beta).reshape(p.shape)
        assert np.max(abs(np.log(q/p))) <= core.BOUND+1e-8
        return q
    rows = {str(o): core.compare(c["y"], c["p"], predict(o, c["p"])) for o, c in cases.items()}
    refs = {"Frozen": core.frozen_proxies()}
    registry = {"R65": ("round65_cell30_seven_family_grand_pareto_20261104", "causal_selected"),
                "R81": ("round81_cell30_eight_phase_harmonic_bayes_20261104", "c30_r81_eight_phase_ultra_mae_rmse"),
                "R83": ("round83_cell30_sunday16h_upweighted_20261105", "c30_r83_sunday16h_peak_mae_rmse")}
    for name, (directory, stem) in registry.items():
        refs[name] = {o: np.load(core.ROOT/directory/"predictions"/str(o)/f"{stem}.npy", allow_pickle=False)
                      for o in core.ORIGINS}
    stress = {name: {str(o): core.compare(cases[o]["y"], p, predict(o, p)) for o, p in reference.items()}
              for name, reference in refs.items()}
    passed = bool(lock["fit_success"] and all(min(v["gain_pct"]) >= .01 for v in rows.values())
                  and all(min(v["gain_pct"]) >= -1e-8 for rs in stress.values() for v in rs.values()))
    np.savez_compressed(HERE/"trial04_predictions.npz", **{str(o): predict(o, c["p"]) for o, c in cases.items()})
    core.write(HERE/"trial04_evaluation.json", {"selection_sha256": core.sha(path),
        "predictions_sha256": core.sha(HERE/"trial04_predictions.npz"), "weekday_proxy": rows,
        "legacy_stress_not_sealed_sunday": stress, "offline_gate_passed": passed,
        "accepted_improvement_count": 0, "pending_three_reviews": True, "formal_csv": None,
        "official_submission": False, "official_five_percent_verified": False,
        "sunday_development_or_reserve_scored": False})
    print(core.json.dumps({"gate": passed, "weekday": rows}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    args = parser.parse_args()
    {"select": select, "evaluate": evaluate}[args.stage]()
