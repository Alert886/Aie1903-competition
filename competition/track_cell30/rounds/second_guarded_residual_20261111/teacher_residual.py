"""Two-seed agreement gates for globally Sunday-protected residual teachers."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import residual as core


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "weekend_transfer_20261111"
NAMES = tuple(f"{kind}_{head}" for kind in ("linear", "mlp") for head in core.METRICS)


def teacher(origin):
    prepared = HERE / "teacher_inputs" / f"{origin}.npz"
    metadata = core.read(prepared.with_suffix(".json"))
    if (metadata["prepared_sha256"] != core.sha(prepared)
            or metadata["global_protocol_wrapper_sha256"] != core.sha(HERE / "prepare_teacher.py")
            or not metadata["all_protected_blocks_globally_excluded"]
            or any(x["visible_sunday"] != 24 for x in metadata["domains"].values())):
        raise ValueError("Protected teacher preparation identity changed")
    env = core.read(HERE / "teacher_trained/environment.json")
    if env["script_sha256"] != core.sha(PREVIOUS / "train_gpu.py"):
        raise ValueError("Teacher training executable changed")
    groups, files = [], {}
    for kind in ("linear", "mlp"):
        seeds = []
        for seed in (1903, 42):
            path = HERE / "teacher_trained" / f"{origin}_{kind}_s{seed}.npz"
            info = core.read(path.with_suffix(".json"))
            if info["input_sha256"] != core.sha(prepared) or info["forecast_sha256"] != core.sha(path):
                raise ValueError("Teacher forecast identity changed")
            with np.load(path, allow_pickle=False) as data:
                p = data["cell30"].astype(float)
            if p.shape != (5, 289, 30) or not np.isfinite(p).all() or (p < 0).any():
                raise ValueError("Invalid teacher output")
            seeds.append(p)
            files[path.name] = info["forecast_sha256"]
        groups.append(np.stack(seeds))
    return groups, files


def columns(p, groups):
    out = []
    for seeds in groups:
        differences = seeds - p[None, None]
        # A direction is active only when both independently seeded fits agree.
        agreement = differences[0] * differences[1] > 0
        delta = np.clip(differences.mean(axis=0), -.18*p, .18*p) * agreement
        out.extend(delta)
    return np.asarray(out).reshape(10, -1).T


class Risk:
    def __init__(self, case, groups):
        self.y = case["y"].ravel()
        self.p = case["p"].ravel()
        self.d = columns(case["p"], groups)
        self.ref = core.scores(case["y"], case["p"])
        self.weights = np.zeros((4, len(self.y)))
        self.weights[0] = 1 / (len(self.y)*self.ref[0])
        for k, mask in enumerate((self.y > 0, self.y >= 3e5, self.y >= 1e6), 1):
            self.weights[k, mask] = 100 / (mask.sum()*self.y[mask]*self.ref[k+1])

    def evaluate(self, beta):
        e = self.p + self.d @ beta - self.y
        rms = np.sqrt(np.mean(e**2))
        val = np.insert(self.weights @ abs(e), 1, rms/self.ref[1])-1
        jac = np.insert((self.weights*np.sign(e)) @ self.d, 1,
                        e @ self.d/(len(e)*rms*self.ref[1]), axis=0)
        return val, jac


def identity(forecasts):
    return {"evaluator": core.sha(Path(__file__)), "core": core.sha(HERE / "residual.py"),
            "plan": core.sha(HERE / "TRIAL02_PLAN.json"), "proxy": core.sha(HERE / "weekday_proxies.npz"),
            "prepare": core.sha(HERE / "prepare_teacher.py"), "teachers": forecasts}


def select():
    path = HERE / "trial02_selection.json"
    if path.exists():
        raise FileExistsError(path)
    cases = core.load()
    groups, fingerprints = {}, {}
    for o in core.FIT:
        groups[o], fingerprints[str(o)] = teacher(o)
    risks = [Risk(cases[o], groups[o]) for o in core.FIT]
    utility = np.array([.30, .30, .10, .15, .15])

    def value(v):
        return -v[-1] + .2*np.mean([utility @ r.evaluate(v[:-1])[0] for r in risks]) + .003*np.sum(v[:-1]**2)

    def gradient(v):
        return np.r_[.2*np.mean([utility @ r.evaluate(v[:-1])[1] for r in risks], axis=0) + .006*v[:-1], -1.]

    def constraint(v):
        return np.r_[.5-v[:-1].sum(), *[-r.evaluate(v[:-1])[0]-v[-1] for r in risks]]

    def jac(v):
        return np.vstack((np.r_[-np.ones(10), 0.], *[np.c_[-r.evaluate(v[:-1])[1], -np.ones(5)] for r in risks]))

    sol = minimize(value, np.zeros(11), jac=gradient, method="SLSQP", bounds=[(0., .5)]*10+[(0., .05)],
                   constraints={"type": "ineq", "fun": constraint, "jac": jac},
                   options={"maxiter": 350, "ftol": 1e-11})
    core.write(path, {"identity": identity(fingerprints), "names": NAMES, "weights": sol.x[:-1].tolist(),
                      "fit_origins": core.FIT, "fit_success": bool(sol.success and constraint(sol.x).min() >= -1e-8),
                      "status": str(sol.message), "min_fit_gain_fraction": float(sol.x[-1]),
                      "diagnostic_origin_not_in_objective": 1439})
    print(core.read(path), flush=True)


def evaluate():
    lock = core.read(HERE / "trial02_selection.json")
    cases, beta = core.load(), np.asarray(lock["weights"])
    if (beta < 0).any() or beta.sum() > .5+1e-8:
        raise ValueError("Invalid bounded mixture weights")
    groups, fingerprints = {}, {}
    for o in core.ORIGINS:
        groups[o], fingerprints[str(o)] = teacher(o)
    if lock["identity"] != identity({str(o): fingerprints[str(o)] for o in core.FIT}):
        raise ValueError("Frozen teacher selection changed")
    records, packed = {}, {}
    for o, c in cases.items():
        p = c["p"] + (columns(c["p"], groups[o]) @ beta).reshape(c["p"].shape)
        assert np.max(np.abs(np.log(p/c["p"]))) <= core.BOUND+1e-8
        packed[str(o)] = p
        records[str(o)] = core.compare(c["y"], c["p"], p)
    frozen = core.frozen_proxies()
    refs = {"Frozen": frozen}
    registry = {"R65": ("round65_cell30_seven_family_grand_pareto_20261104", "causal_selected"),
                "R81": ("round81_cell30_eight_phase_harmonic_bayes_20261104", "c30_r81_eight_phase_ultra_mae_rmse"),
                "R83": ("round83_cell30_sunday16h_upweighted_20261105", "c30_r83_sunday16h_peak_mae_rmse")}
    for name, (directory, stem) in registry.items():
        refs[name] = {o: np.load(core.ROOT/directory/"predictions"/str(o)/f"{stem}.npy", allow_pickle=False)
                      for o in core.ORIGINS}
    stress = {}
    for name, reference in refs.items():
        stress[name] = {}
        for o, p in reference.items():
            q = p + (columns(p, groups[o]) @ beta).reshape(p.shape)
            stress[name][str(o)] = core.compare(cases[o]["y"], p, q)
    passed = bool(lock["fit_success"] and all(min(v["gain_pct"]) >= .01 for v in records.values())
                  and all(min(v["gain_pct"]) >= -1e-8 for rows in stress.values() for v in rows.values()))
    np.savez_compressed(HERE/"trial02_predictions.npz", **packed)
    report = {"selection_sha256": core.sha(HERE/"trial02_selection.json"),
              "predictions_sha256": core.sha(HERE/"trial02_predictions.npz"), "weekday_proxy": records,
              "legacy_stress_not_sealed_sunday": stress, "offline_gate_passed": passed,
              "accepted_improvement_count": 0, "pending_three_reviews": True,
              "formal_csv": None, "official_submission": False, "official_five_percent_verified": False,
              "sunday_development_or_reserve_scored": False, "all_teacher_files": fingerprints}
    core.write(HERE/"trial02_evaluation.json", report)
    print(core.json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    args = parser.parse_args()
    {"select": select, "evaluate": evaluate}[args.stage]()
