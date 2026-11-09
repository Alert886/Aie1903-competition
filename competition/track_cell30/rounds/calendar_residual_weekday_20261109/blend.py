"""Evaluate a new causal calendar bank against the released Cell30 predictor."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import calendar_heads as cal
import local_routes as routed


HERE = Path(__file__).resolve().parent
STABLE = HERE.parent / "cell_stable_weekday_20261109"
sys.path.insert(0, str(STABLE))
import run as previous


base = previous.base
REPORT = HERE / "results"
CSV = "cell30_WEEKDAY_CALENDAR_GUARDED_TEST_1728.csv"
FIT = (base.EARLY, *base.DEV)
LIMIT = .9
SECOND = [419470.4158, 863985.5115, 33.3211, 29.9891, 25.5537]
RECORD = [419470.4158, 853683.0441, 33.3211, 29.9891, 25.5262]
BEST_SOURCE = "https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-second-guarded-official-20261108"
STABLE_SOURCE = "https://github.com/Alert886/Aie1903-competition/tree/b14e0d8a9943ae982462b0e66e64e43aa931bfec/competition/track_cell30/rounds/cell_stable_weekday_20261109"


def method_hash():
    paths = [Path(__file__), HERE / "calendar_heads.py", HERE / "local_routes.py", STABLE / "run.py",
             STABLE / "results/stress/selection.json", previous.AFFINE / "study.py"]
    return {f"{p.parent.name}/{p.name}": base.phase.digest(p) for p in paths}


def load(origins):
    windows, template = base.load_windows(origins, with_bank=True)
    folder = STABLE / "results/stress"
    lock_path = folder / "selection.json"
    lock = base.read_json(lock_path)
    report = base.read_json(folder / "evaluation.json")
    if (lock["method_sha256"] != previous.lock_source()
            or report["selection_sha256"] != base.phase.digest(lock_path)
            or report["release"] != "stress_joint"):
        raise ValueError("Unexpected incumbent identity")
    rules = lock["arms"][report["release"]]["rules"]
    for o, w in windows.items():
        p = previous.forecast(w, rules)
        if o == base.FINAL:
            path = folder / report["formal"]["file"]
            if base.phase.digest(path) != report["formal"]["sha256"]:
                raise ValueError("Incumbent test file changed")
            np.testing.assert_allclose(p, pd.read_csv(path, index_col=0).to_numpy(), rtol=1e-14, atol=1e-9)
        elif o in base.ORIGINS:
            known = report["arms"][report["release"]]["windows"][base.label(o)]["new"]
            np.testing.assert_allclose(base.scores(w.truth, p), list(known.values()), rtol=1e-12)
        windows[o] = replace(w, incumbent=p)
    return windows, template


def basis(w):
    p, s = w.incumbent, w.snapshot
    h, prior = cal.heads(w.history)
    gate = base.phase.gate
    scale = np.maximum(p, 1.)
    upper = gate(p, 1.3e6, 3e6) * gate(prior["p2"], .5, .85)
    lower = (1 - gate(p, 2e5, 9e5)) * (1 - .6 * prior["p2"])
    middle = gate(p, 2.5e5, 6e5) * (1 - gate(p, 1.1e6, 3e6))
    night = np.mean([base.phase.phase_id((s["minutes"] + step) % 1440) == 7
                     for step in (-10, -5, 0, 5, 10)], axis=0)[:, None]
    lower_support = 1 - gate(prior["p1"], .30, .9)
    common_mean = np.median([q.mean(axis=0) for q in w.quantiles.values()], axis=0)
    lower_q = np.median([q[2] for q in w.quantiles.values()], axis=0)
    upper_q = np.median([q[6] for q in w.quantiles.values()], axis=0)
    blend_inputs = {
        **{name: (pred, 1.) for name, pred in h.items()},
        "low_mape": (h["cal_mape"], lower), "low_empirical": (h["calendar_geo"], lower * lower_support),
        "low_quantile": (lower_q, lower), "mid_mask1": (h["cal_mask1"], middle),
        "high_mask2": (h["cal_mask2"], gate(p, 7e5, 1.9e6)),
        "high_mean": (h["cal_rmse"], upper), "high_ensemble": (common_mean, upper),
        "night_mean": (h["cal_rmse"], upper * night), "night_quantile": (upper_q, upper * night),
        "legacy_median": (w.heads["shared"]["median"], 1.), "legacy_mean": (w.heads["shared"]["mean"], 1.),
        "peak_recent": (h["calendar_recent"], upper), "recent_low": (h["calendar_recent"], lower),
    }
    return {name: g * np.clip(proposal - p, -.45 * scale, .45 * scale)
            for name, (proposal, g) in blend_inputs.items()}


def calc(w, bank, weights):
    if set(bank) != set(weights) or sum(abs(x) for x in weights.values()) > LIMIT + 1e-8:
        raise ValueError("Invalid frozen weights")
    output = w.incumbent + sum(weights[key] * delta for key, delta in bank.items())
    if (output < 0).any() or not np.isfinite(output).all():
        raise ValueError("Invalid candidate predictions")
    return output


def evaluate_window(w, p):
    n = len(w.truth)
    return base.change(w.truth, w.incumbent[:n], p[:n])


def route_bank(w, bank):
    return routed.split_basis(w, bank, base.phase.gate)


def predict(w, bank, arm):
    if "rules" in arm:
        return routed.predict(w, route_bank(w, bank), arm["rules"])
    return calc(w, bank, arm["weights"])


def fit_routes(windows, bank, strict):
    grouped = {o: route_bank(w, bank[o]) for o, w in windows.items()}
    rules = routed.changes_for(windows, grouped, previous.per_cell, strict)
    changes = {base.label(o): evaluate_window(w, routed.predict(w, grouped[o], rules)) for o, w in windows.items()}
    score_weights = np.array([.30, .30, .10, .15, .15])
    utility = max(score_weights @ list(changes[base.label(o)]["error_change_pct"].values()) for o in base.DEV)
    return {"eligible": all(previous.strict(row) for row in changes.values()), "rules": rules,
            "objective": float(utility) / 100., "status": {k: len(v) for k, v in rules.items()}, "fitting": changes}


def fit(windows, bank, robust):
    names = list(next(iter(bank.values())))
    losses = []
    matrix = {}
    for o, w in windows.items():
        n = len(w.truth)
        d = np.column_stack([bank[o][name][:n].ravel() for name in names])
        matrix[o] = np.column_stack((d, -d))
        losses.append(base.Loss(w, matrix[o]))
    stress = []
    if robust:
        for o in base.DEV:
            w = windows[o]
            for factor in (.97, 1.03):
                stress.append(base.Loss(replace(w, truth=w.truth * factor), matrix[o]))
    size = 2 * len(names)
    margin = np.array([.0002, .00015, .002, .0008, .0008])
    utility = np.array([.30, .30, .10, .15, .15])

    def objective(x):
        return .60 * x[-1] + .40 * np.mean([utility @ l.evaluate(x[:-1])[0] for l in losses[1:]])

    def gradient(x):
        avg = np.mean([utility @ l.evaluate(x[:-1])[1] for l in losses[1:]], axis=0)
        return np.r_[.40 * avg, .60]

    def constraints(x):
        scores = [l.evaluate(x[:-1])[0] for l in losses]
        stress_scores = [l.evaluate(x[:-1])[0] for l in stress]
        return np.r_[LIMIT - x[:-1].sum(), *[-v - margin for v in scores],
                     [x[-1] - utility @ v for v in scores[1:]], *[-v + .0008 for v in stress_scores]]

    def jac(x):
        grads = [l.evaluate(x[:-1])[1] for l in losses]
        stress_grads = [l.evaluate(x[:-1])[1] for l in stress]
        return np.vstack((np.r_[-np.ones(size), 0.], *[np.c_[-j, np.zeros(5)] for j in grads],
                         *[np.r_[-utility @ j, 1.] for j in grads[1:]],
                         *[np.c_[-j, np.zeros(5)] for j in stress_grads]))

    solution = minimize(objective, np.zeros(size + 1), jac=gradient, method="SLSQP",
                        constraints={"type": "ineq", "fun": constraints, "jac": jac},
                        bounds=[(0., .35)] * size + [(-1., 0.)], options={"maxiter": 375, "ftol": 1e-12})
    split = len(names)
    coef = solution.x[:split] - solution.x[split:-1]
    weights = dict(zip(names, coef.tolist()))
    changes = {base.label(o): evaluate_window(w, calc(w, bank[o], weights)) for o, w in windows.items()}
    eligible = bool(solution.success and constraints(solution.x).min() >= -1e-8
                    and all(previous.strict(row) for row in changes.values()))
    return {"eligible": eligible, "weights": weights, "objective": float(solution.fun),
            "status": str(solution.message), "fitting": changes}


def select(local=False):
    path = REPORT / "selection.json"
    if path.exists():
        raise FileExistsError(path)
    windows, _ = load(FIT)
    bank = {o: basis(w) for o, w in windows.items()}
    if local:
        arms = {name: fit_routes(windows, bank, strict)
                for name, strict in (("local_balanced", False), ("local_guarded", True))}
    else:
        arms = {name: fit(windows, bank, robust) for name, robust in (("calendar", False), ("stress_calendar", True))}
    chosen = min((name for name, arm in arms.items() if arm["eligible"]),
                 key=lambda name: arms[name]["objective"], default=None)
    base.write_json(path, {"method_sha256": method_hash(), "fit_original_origins": [861, 1150],
                          "early_fit_weekday_rows": [288, 571], "chosen_before_1439": chosen, "arms": arms})
    for name, arm in arms.items():
        print(name, arm["eligible"], arm["status"], arm["objective"])
        print({k: [round(x, 6) for x in row["error_change_pct"].values()] for k, row in arm["fitting"].items()})
    print("Frozen", chosen, base.phase.digest(path))


def evaluate():
    path = REPORT / "selection.json"
    lock = base.read_json(path)
    if lock["method_sha256"] != method_hash():
        raise ValueError("Frozen method changed")
    windows, _ = load(base.ORIGINS)
    bank = {o: basis(w) for o, w in windows.items()}
    truth = np.concatenate([w.truth for w in windows.values()])
    old = np.concatenate([w.incumbent for w in windows.values()])
    arms = {}
    for name, arm in lock["arms"].items():
        preds = {o: predict(w, bank[o], arm) for o, w in windows.items()}
        rows = {base.label(o): evaluate_window(w, preds[o]) for o, w in windows.items()}
        for o in base.DEV:
            if rows[base.label(o)] != arm["fitting"][base.label(o)]:
                raise ValueError("Fitting replay differs")
        arms[name] = {"all_five_each_window": all(previous.strict(row) for row in rows.values()),
                      "windows": rows, "pool": base.change(truth, old, np.concatenate(list(preds.values())))}
        print(name, arms[name]["all_five_each_window"], {k: [round(v, 6) for v in row["error_change_pct"].values()]
                                                      for k, row in rows.items()})
        print("pooled", arms[name]["pool"]["new"], arms[name]["pool"]["error_change_pct"])
    picked = lock["chosen_before_1439"]
    approved = picked is not None and arms[picked]["all_five_each_window"]
    report = {"selection_sha256": base.phase.digest(path), "chosen_before_1439": picked,
              "release": picked if approved else "incumbent", "official_comparison_source": BEST_SOURCE,
              "incumbent_source": STABLE_SOURCE, "official_second_guarded": base.keyed(SECOND),
              "official_metric_records": base.keyed(RECORD), "arms": arms, "formal": None}
    if approved:
        final, template = load((base.FINAL,))
        w = final[base.FINAL]
        output = predict(w, basis(w), lock["arms"][picked])
        csv = REPORT / CSV
        pd.DataFrame(output, index=template.index, columns=template.columns).to_csv(
            csv, lineterminator="\n", float_format="%.12f")
        read = pd.read_csv(csv, index_col=0)
        if read.shape != (289, 30) or not read.index.equals(template.index) or not read.columns.equals(template.columns):
            raise ValueError("Invalid formal CSV layout")
        np.testing.assert_allclose(read.to_numpy(), output, rtol=1e-14, atol=1e-9)
        report["formal"] = {"file": csv.name, "sha256": base.phase.digest(csv), "original_origin": 1728,
                            "rows": 289, "csv_columns": 31, "weekday_input_rows": base.FINAL, "scored": False}
    base.write_json(REPORT / "evaluation.json", report)
    print("Release", report["release"], report["formal"])


def main():
    global REPORT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "local-select", "evaluate"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    REPORT = args.output
    REPORT.mkdir(parents=True, exist_ok=True)
    if args.stage == "evaluate":
        evaluate()
    else:
        select(local=args.stage == "local-select")


if __name__ == "__main__":
    main()
