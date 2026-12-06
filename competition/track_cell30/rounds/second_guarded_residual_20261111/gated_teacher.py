"""Flow-specific, direction-restricted teacher corrections with frozen gates."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import teacher_residual as parent


core = parent.core
HERE = Path(__file__).resolve().parent
NAMES = tuple(f"{kind}_{head}" for kind in ("linear", "mlp")
              for head in ("low_mape_down", "middle_mask1_down", "middle_mae", "high_rmse_up", "high_mask2"))


def columns(p, groups):
    logp = np.log(np.maximum(p, 1.))
    first = 1/(1+np.exp(np.clip((np.log(3e5)-logp)/.25, -30, 30)))
    second = 1/(1+np.exp(np.clip((np.log(1e6)-logp)/.25, -30, 30)))
    low, middle, high = 1-first, first*(1-second), second
    out = []
    for seeds in groups:
        d = seeds-p[None, None]
        agree = d[0]*d[1] > 0
        d = np.clip(d.mean(axis=0), -.18*p, .18*p)*agree
        out.extend((low*np.minimum(d[2], 0.), middle*np.minimum(d[3], 0.),
                    middle*d[0], high*np.maximum(d[1], 0.), high*d[4]))
    return np.asarray(out).reshape(10, -1).T


class Risk(parent.Risk):
    def __init__(self, case, groups):
        super().__init__(case, groups)
        self.d = columns(case["p"], groups)


def identity(files):
    return parent.identity(files) | {"gated_evaluator": core.sha(Path(__file__)),
                                     "gated_plan": core.sha(HERE/"TRIAL03_PLAN.json")}


def select():
    path = HERE/"trial03_selection.json"
    if path.exists():
        raise FileExistsError(path)
    cases, groups, files = core.load(), {}, {}
    for o in core.FIT:
        groups[o], files[str(o)] = parent.teacher(o)
    risks = [Risk(cases[o], groups[o]) for o in core.FIT]
    utility = np.array([.30, .30, .10, .15, .15])

    def value(v):
        return -v[-1]+.2*np.mean([utility@r.evaluate(v[:-1])[0] for r in risks])+.003*np.sum(v[:-1]**2)

    def gradient(v):
        return np.r_[.2*np.mean([utility@r.evaluate(v[:-1])[1] for r in risks], axis=0)+.006*v[:-1], -1.]

    def constraint(v):
        return np.r_[.5-v[:-1].sum(), *[-r.evaluate(v[:-1])[0]-v[-1] for r in risks]]

    def jac(v):
        return np.vstack((np.r_[-np.ones(10), 0.], *[np.c_[-r.evaluate(v[:-1])[1], -np.ones(5)] for r in risks]))

    sol = minimize(value, np.zeros(11), jac=gradient, method="SLSQP", bounds=[(0., .5)]*10+[(0., .05)],
                   constraints={"type": "ineq", "fun": constraint, "jac": jac},
                   options={"maxiter": 350, "ftol": 1e-11})
    core.write(path, {"identity": identity(files), "names": NAMES, "weights": sol.x[:-1].tolist(),
                      "fit_origins": core.FIT, "fit_success": bool(sol.success and constraint(sol.x).min() >= -1e-8),
                      "status": str(sol.message), "min_fit_gain_fraction": float(sol.x[-1]),
                      "diagnostic_origin_not_in_objective": 1439})
    print(core.read(path), flush=True)


def evaluate():
    lock = core.read(HERE/"trial03_selection.json")
    cases, beta, groups, files = core.load(), np.asarray(lock["weights"]), {}, {}
    if (beta < 0).any() or beta.sum() > .5+1e-8:
        raise ValueError("Invalid gated weights")
    for o in core.ORIGINS:
        groups[o], files[str(o)] = parent.teacher(o)
    if lock["identity"] != identity({str(o): files[str(o)] for o in core.FIT}):
        raise ValueError("Frozen gated selection changed")
    rows, packed = {}, {}
    for o, c in cases.items():
        p = c["p"]+(columns(c["p"], groups[o])@beta).reshape(c["p"].shape)
        assert np.max(abs(np.log(p/c["p"]))) <= core.BOUND+1e-8
        rows[str(o)] = core.compare(c["y"], c["p"], p)
        packed[str(o)] = p
    refs = {"Frozen": core.frozen_proxies()}
    registry = {"R65": ("round65_cell30_seven_family_grand_pareto_20261104", "causal_selected"),
                "R81": ("round81_cell30_eight_phase_harmonic_bayes_20261104", "c30_r81_eight_phase_ultra_mae_rmse"),
                "R83": ("round83_cell30_sunday16h_upweighted_20261105", "c30_r83_sunday16h_peak_mae_rmse")}
    for name, (directory, stem) in registry.items():
        refs[name] = {o: np.load(core.ROOT/directory/"predictions"/str(o)/f"{stem}.npy", allow_pickle=False)
                      for o in core.ORIGINS}
    stress = {name: {str(o): core.compare(cases[o]["y"], p, p+(columns(p, groups[o])@beta).reshape(p.shape))
                     for o, p in reference.items()} for name, reference in refs.items()}
    passed = bool(lock["fit_success"] and all(min(v["gain_pct"]) >= .01 for v in rows.values())
                  and all(min(v["gain_pct"]) >= -1e-8 for rs in stress.values() for v in rs.values()))
    np.savez_compressed(HERE/"trial03_predictions.npz", **packed)
    report = {"selection_sha256": core.sha(HERE/"trial03_selection.json"),
              "predictions_sha256": core.sha(HERE/"trial03_predictions.npz"), "weekday_proxy": rows,
              "legacy_stress_not_sealed_sunday": stress, "offline_gate_passed": passed,
              "accepted_improvement_count": 0, "pending_three_reviews": True,
              "formal_csv": None, "official_submission": False, "official_five_percent_verified": False,
              "sunday_development_or_reserve_scored": False, "all_teacher_files": files}
    core.write(HERE/"trial03_evaluation.json", report)
    print(core.json.dumps({"gate": passed, "weekday": rows}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    args = parser.parse_args()
    {"select": select, "evaluate": evaluate}[args.stage]()
