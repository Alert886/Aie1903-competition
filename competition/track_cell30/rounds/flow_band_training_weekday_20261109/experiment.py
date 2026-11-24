"""Compare weekday residual heads trained across all flows and by flow band."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import flow_heads as flow
import conditional


HERE = Path(__file__).resolve().parent
CALENDAR = HERE.parent / "calendar_residual_weekday_20261109"
sys.path.insert(0, str(CALENDAR))
import blend as incumbent


base = incumbent.base
RESULTS = HERE / "results"
LIMIT = .82
CSV = "cell30_WEEKDAY_FLOW_BANDS_TEST_1728.csv"


def source_hash():
    return incumbent.method_hash() | {p.name: base.phase.digest(p)
                                      for p in (Path(__file__), HERE / "flow_heads.py", HERE / "conditional.py")}


def banks(window, past):
    heads, counts = flow.predict_all(window, past)
    return decorate(window, heads), counts


def conditional_banks(window, past):
    heads, counts = conditional.predict(window, past)
    return decorate(window, heads), counts


def decorate(window, heads):
    p, s = window.incumbent, window.snapshot
    gate = base.phase.gate
    low = (1 - gate(p, 2e5, 7e5)) * (1 - .6 * s["p2"])
    mid = gate(p, 2.2e5, 6e5) * (1 - gate(p, 1.2e6, 2.5e6))
    high = gate(p, 1.1e6, 2.8e6) * gate(s["p2"], .45, .85)
    night = np.mean([base.phase.phase_id((s["minutes"] + step) % 1440) == 7
                     for step in (-10, -5, 0, 5, 10)], axis=0)[:, None]
    output = {}
    for mode, bank in heads.items():
        options = {**bank, "low_mape": low * bank["mape"], "mid_mask1": mid * bank["mask1"],
                   "high_mask2": high * bank["mask2"], "peak_rmse": high * bank["rmse"],
                   "night_rmse": night * high * bank["rmse"], "night_mae": night * high * bank["mae"]}
        output[mode] = {k: np.clip(delta, -.40 * p, .40 * p) for k, delta in options.items()}
    return output


def focused_banks(w, past):
    variants, counts = banks(w, past)
    p, s = w.incumbent, w.snapshot
    gate = base.phase.gate
    low = (1 - gate(p, 1.6e5, 5.6e5)) * (1 - gate(s["p1"], .33, .8))
    mid = gate(p, 2.5e5, 5.8e5) * (1 - gate(p, 8e5, 1.2e6))
    bulk = gate(p, 1e6, 1.25e6) * (1 - gate(p, 2.50e6, 3e6))
    high = gate(p, 9e5, 1.4e6)
    night = (s["phase"] == 7)[:, None]
    qlow = np.median([a[2] for a in w.quantiles.values()], axis=0)
    qmed = np.median([a[4] for a in w.quantiles.values()], axis=0)
    profile = s["x"][..., 2] * s["scale"]
    common = variants["shared"]
    out = {}
    for mode in ("shared", "soft"):
        group = variants[mode]
        proposed = {"low_mape_floor": low * np.minimum(common["mape"], 0.),
                    "low_q_floor": low * np.minimum(qlow - p, 0.),
                    "low_profile_floor": low * np.minimum(.6 * qmed + .4 * profile - p, 0.),
                    "mid_mask1": mid * common["mask1"],
                    "mid_clock": mid * (s["clock_mask1"] - p),
                    "mid_mean": mid * common["rmse"],
                    "rmse": bulk * group["rmse"], "mae": bulk * group["mae"],
                    "mask1": bulk * group["mask1"], "mask2": bulk * group["mask2"],
                    "night_rmse": bulk * night * group["rmse"],
                    "shared_high_mask": high * common["mask2"],
                    "shared_high_mae": high * common["mae"],
                    "shared_high_clock": high * (s["clock_mask2"] - p)}
        out[f"focused_{mode}"] = {k: np.clip(d, -.40 * p, .40 * p) for k, d in proposed.items()}
    return out, counts


BUILDERS = {"select": banks, "focused-select": focused_banks, "conditional-select": conditional_banks}


def predict(w, d, weights):
    if set(d) != set(weights) or sum(abs(x) for x in weights.values()) > LIMIT + 1e-8:
        raise ValueError("Invalid blend weights")
    p = w.incumbent + sum(weights[name] * delta for name, delta in d.items())
    if (p < 0).any() or not np.isfinite(p).all():
        raise ValueError("Invalid predictions")
    return p


def score(w, pred):
    return base.change(w.truth, w.incumbent, pred)


def fit(windows, candidates, mode):
    names = list(candidates[next(iter(windows))][mode])
    losses = []
    for o, w in windows.items():
        matrix = np.column_stack([d.ravel() for d in candidates[o][mode].values()])
        losses.append(base.Loss(w, np.column_stack((matrix, -matrix))))
    size = 2 * len(names)
    floor = np.array([.0010, .0010, .0018, .0012, .0012])
    utility = np.array([.30, .30, .10, .15, .15])

    def objective(x):
        return -x[-1] + 30 * np.mean([utility @ loss.evaluate(x[:-1])[0] for loss in losses])

    def jac(x):
        return np.r_[30 * np.mean([utility @ loss.evaluate(x[:-1])[1] for loss in losses], axis=0), -1.]

    def constraints(x):
        return np.r_[LIMIT - x[:-1].sum(), *[-loss.evaluate(x[:-1])[0] - floor * x[-1] for loss in losses]]

    def constraint_jac(x):
        return np.vstack((np.r_[-np.ones(size), 0.], *[np.c_[-l.evaluate(x[:-1])[1], -floor] for l in losses]))

    bounds = [(0., .4)] * len(names) + [(0., 0. if name.endswith("_floor") else .4) for name in names]
    result = minimize(objective, np.zeros(size + 1), jac=jac, method="SLSQP",
                      bounds=bounds + [(0., 10.)],
                      constraints={"type": "ineq", "fun": constraints, "jac": constraint_jac},
                      options={"maxiter": 400, "ftol": 1e-12})
    coef = result.x[:len(names)] - result.x[len(names):-1]
    weights = dict(zip(names, coef.tolist()))
    changes = {base.label(o): score(w, predict(w, candidates[o][mode], weights)) for o, w in windows.items()}
    passes = bool(result.success and constraints(result.x).min() >= -1e-8
                  and all(incumbent.previous.strict(row) for row in changes.values()))
    return {"eligible": passes, "status": str(result.message), "objective": float(result.fun),
            "fitting": changes, "weights": weights, "fitting_floor_pct": base.keyed(100 * floor * result.x[-1])}


def select(path, stage):
    if path.exists():
        raise FileExistsError(path)
    history, _ = incumbent.load((base.EARLY, *base.DEV))
    windows = {o: history[o] for o in base.DEV}
    assemble = BUILDERS[stage]
    fitting = {o: assemble(w, history) for o, w in windows.items()}
    candidates = {o: data[0] for o, data in fitting.items()}
    arms = {name: fit(windows, candidates, name) for name in next(iter(candidates.values()))}
    chosen = min((k for k, v in arms.items() if v["eligible"]), key=lambda k: arms[k]["objective"], default=None)
    base.write_json(path, {"method_sha256": source_hash(), "chosen_before_1439": chosen,
                          "original_fitting_origins": [861, 1150], "cutoffs": flow.CUTS.tolist(), "stage": stage,
                          "training_counts": {base.label(o): v[1] for o, v in fitting.items()}, "arms": arms})
    for name, trial in arms.items():
        print(name, trial["eligible"], trial["status"], trial["objective"],
              {o: [round(x, 6) for x in row["error_change_pct"].values()] for o, row in trial["fitting"].items()})
    print("Frozen", chosen, base.phase.digest(path))


def band_diagnostic(w, pred):
    d = np.abs(w.truth - pred) - np.abs(w.truth - w.incumbent)
    sq = (w.truth - pred) ** 2 - (w.truth - w.incumbent) ** 2
    r = np.searchsorted(flow.CUTS, w.incumbent, side="right")
    size = w.truth.size
    rmse = base.scores(w.truth, w.incumbent)[1] + base.scores(w.truth, pred)[1]
    return [{"points": int((r == k).sum()), "mae_change_contribution": float(d[r == k].sum() / size),
             "rmse_change_contribution": float(sq[r == k].sum() / (size * rmse))} for k in range(4)]


def evaluate(path):
    lock = base.read_json(path)
    if lock["method_sha256"] != source_hash():
        raise ValueError("Method changed after selection")
    history, _ = incumbent.load((base.EARLY, *base.ORIGINS))
    windows = {o: history[o] for o in base.ORIGINS}
    assemble = BUILDERS[lock["stage"]]
    evaluated = {o: assemble(w, history) for o, w in windows.items()}
    y = np.concatenate([w.truth for w in windows.values()])
    p = np.concatenate([w.incumbent for w in windows.values()])
    reports = {}
    for name, arm in lock["arms"].items():
        pred = {o: predict(w, evaluated[o][0][name], arm["weights"]) for o, w in windows.items()}
        changes = {base.label(o): score(w, pred[o]) for o, w in windows.items()}
        for o in base.DEV:
            if changes[base.label(o)] != arm["fitting"][base.label(o)]:
                raise ValueError("Fitting score replay differs")
        fixed_ablation = {base.label(o): score(w, w.incumbent + .20 * evaluated[o][0][name]["rmse"])
                          for o, w in windows.items()}
        reports[name] = {"windows": changes, "pooled": base.change(y, p, np.concatenate(list(pred.values()))),
                         "passes_every_window": all(incumbent.previous.strict(r) for r in changes.values()),
                         "fixed_rmse_head_at_20_pct": fixed_ablation,
                         "check_predicted_bands": band_diagnostic(windows[base.CHECK], pred[base.CHECK])}
        print(name, reports[name]["passes_every_window"],
              {o: [round(x, 6) for x in row["error_change_pct"].values()] for o, row in changes.items()})
        print("pooled", reports[name]["pooled"]["new"], reports[name]["pooled"]["error_change_pct"])
    chosen = lock["chosen_before_1439"]
    approved = chosen is not None and reports[chosen]["passes_every_window"]
    report = {"selection_sha256": base.phase.digest(path), "chosen_before_1439": chosen,
              "release": chosen if approved else "incumbent", "arms": reports,
              "training_counts": {base.label(o): v[1] for o, v in evaluated.items()}, "formal": None}
    if approved:
        final, template = incumbent.load((base.FINAL,))
        w = final[base.FINAL]
        estimates, _ = assemble(w, history)
        output = predict(w, estimates[chosen], lock["arms"][chosen]["weights"])
        file = path.parent / CSV
        pd.DataFrame(output, index=template.index, columns=template.columns).to_csv(
            file, float_format="%.12f", lineterminator="\n")
        back = pd.read_csv(file, index_col=0)
        if back.shape != (289, 30) or not back.index.equals(template.index) or not back.columns.equals(template.columns):
            raise ValueError("Invalid test CSV layout")
        np.testing.assert_allclose(back.to_numpy(), output, rtol=1e-14, atol=1e-9)
        report["formal"] = {"file": file.name, "sha256": base.phase.digest(file), "original_origin": 1728,
                            "rows": 289, "csv_columns": 31, "scored": False}
    base.write_json(path.parent / "evaluation.json", report)
    print("Release", report["release"], report["formal"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*BUILDERS, "evaluate"))
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "selection.json"
    if args.stage == "evaluate":
        evaluate(path)
    else:
        select(path, args.stage)


if __name__ == "__main__":
    main()
