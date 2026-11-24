"""Fuse causal out-of-window residual profiles with low-flow calendar heads."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import blend


base = blend.base
RESULT = blend.HERE / "results/residual"
FILE = "cell30_WEEKDAY_CAUSAL_RESIDUAL_TEST_1728.csv"


def source_hash():
    return blend.method_hash() | {"residual.py": base.phase.digest(Path(__file__))}


def residual_bank(w, fitting):
    p = w.incumbent
    gate = base.phase.gate
    slots = (w.origin + np.arange(len(p))) % 288
    offset = np.arange(-12, 13, 3)
    t = (slots[None] + offset[:, None]) % 288
    hour = w.snapshot["minutes"][:, None]
    night = (hour >= 22 * 60) | (hour < 60)
    h, prior = blend.cal.heads(w.history)
    low = (1 - gate(p, 1.6e5, 4.8e5)) * (1 - gate(prior["p1"], .28, .75))
    q20 = np.median([a[1] for a in w.quantiles.values()], axis=0)
    q70 = np.median([a[6] for a in w.quantiles.values()], axis=0)
    tiny = low * (1 - gate(q70, 2.5e5, 6e5))
    high = gate(p, 1.1e6, 2.4e6) * gate(prior["p2"], .60, .93)
    mid = gate(p, 4e5, 9e5) * (1 - gate(p, 1.4e6, 3e6))

    bank = {}

    def add(name, d):
        bank[name] = np.clip(d, -.42 * p, .42 * p)

    add("low_conditional", low * np.minimum(h["cal_mape"] - p, 0.))
    add("tiny_quantile", tiny * np.minimum(q20 - p, 0.))
    add("tiny_scale", -.25 * p * tiny)
    add("mid_mask1", mid * (h["cal_mask1"] - p))
    add("high_mask2", high * (h["cal_mask2"] - p))
    add("high_clock", high * (h["calendar_trend"] - p))
    add("high_tree", high * (h["cal_rmse"] - p))
    add("high_legacy", high * (w.heads["shared"]["mean"] - w.heads["shared"]["median"]))
    add("night_trust", high * night * (q70 - p))
    add("high_scale", .22 * high * p)

    past = [old for old in fitting.values() if old.origin < w.origin]
    ratios, weights, actual = [], [], []
    for i, old in enumerate(past):
        size = min(len(old.truth), 288)
        loc = (np.arange(size) + old.origin) % 288
        ys = np.zeros((288, p.shape[1]))
        zs = np.ones_like(ys)
        seen = np.zeros(288, dtype=bool)
        ys[loc], zs[loc], seen[loc] = old.truth[:size], old.incumbent[:size], True
        r = np.clip((ys + 2e4) / (zs + 2e4), .25, 3.)
        ratios.append(r[t])
        actual.append(ys[t])
        weights.append(seen[t, None] * np.exp(-abs(offset)[:, None, None] / 8.) * .78 ** (len(past) - i - 1))
    targets = dict.fromkeys(("profile_median", "profile_mean", "profile_mape", "profile_mask1", "profile_mask2"),
                            np.ones_like(p))
    if past:
        r = np.concatenate(ratios)
        y = np.concatenate(actual)
        weight = np.broadcast_to(np.concatenate(weights), r.shape)
        fit_weight = weight * (y > 0) / np.maximum(r, .25)
        med = base.phase.weighted_median
        for name, ww in (("profile_median", weight), ("profile_mape", fit_weight),
                         ("profile_mask1", fit_weight * (y >= 3e5)), ("profile_mask2", fit_weight * (y >= 1e6))):
            raw = med(r, ww, np.ones_like(p))
            mass = ww.sum(axis=0)
            targets[name] = 1 + mass / (mass + 9.) * (raw - 1)
        targets["profile_mean"] = 1 + ((r - 1) * weight).sum(axis=0) / (weight.sum(axis=0) + 9.)
    for name, coeff in targets.items():
        add(name, p * (coeff - 1))
    add("profile_peak", p * (targets["profile_mean"] - 1) * high)
    add("profile_night", p * (targets["profile_mean"] - 1) * high * night)
    add("profile_low", p * np.minimum(targets["profile_mape"] - 1, 0.) * low)
    return bank


def combined_bank(w, fitting):
    p, s = w.incumbent, w.snapshot
    bank = residual_bank(w, fitting)
    gate = base.phase.gate
    high = gate(p, 1.2e6, 2.7e6)
    night = (s["phase"] == 7)[:, None]
    bank.update({name: np.clip(delta, -.42 * p, .42 * p) for name, delta in {
        "shared_median": w.heads["shared"]["median"] - p,
        "shared_mean": w.heads["shared"]["mean"] - p,
        "phase_shrink": w.heads["shrink"]["mean"] - p,
        "clock_mask1": s["clock_mask1"] - p,
        "clock_mask2": s["clock_mask2"] - p,
        "high_tail_residual": high * (w.heads["shrink"]["mean"] - w.heads["shared"]["median"]),
        "night_high_scale": night * high * .25 * p,
        "clock_mean": s["x"][..., 2] * s["scale"] - p,
        "clock_median": s["x"][..., 3] * s["scale"] - p,
    }.items()})
    for name, q in w.quantiles.items():
        bank[f"{name}_median"] = np.clip(q[4] - p, -.42 * p, .42 * p)
        bank[f"{name}_mean"] = np.clip(q.mean(axis=0) - p, -.42 * p, .42 * p)
    return bank


def fit_floor(windows, bank, robust):
    names = list(next(iter(bank.values())))
    nominal, stress = [], []
    for o, w in windows.items():
        size = len(w.truth)
        columns = np.column_stack([bank[o][name][:size].ravel() for name in names])
        columns = np.column_stack((columns, -columns))
        nominal.append(base.Loss(w, columns))
        if robust and o in base.DEV:
            # Withhold the stress cases from selection data preparation for 1439.
            peak = (w.snapshot["phase"][:size, None] == 7)
            for y in (.96 * w.truth, 1.04 * w.truth, w.truth * (1 - .16 * peak)):
                stress.append(base.Loss(replace(w, truth=y), columns))
    n = 2 * len(names)
    scale = np.array([.0014, .0014, .0035, .0023, .0023])
    focus = np.array([.30, .30, .10, .15, .15])

    def value(x):
        return -x[-1] + 36 * np.mean([focus @ loss.evaluate(x[:-1])[0] for loss in nominal[1:]])

    def jac(x):
        return np.r_[36 * np.mean([focus @ loss.evaluate(x[:-1])[1] for loss in nominal[1:]], axis=0), -1.]

    def constraints(x):
        return np.r_[blend.LIMIT - x[:-1].sum(),
                     *[-loss.evaluate(x[:-1])[0] - scale * x[-1] for loss in nominal],
                     *[-loss.evaluate(x[:-1])[0] + .001 for loss in stress]]

    def constraint_jac(x):
        return np.vstack((np.r_[-np.ones(n), 0.],
                          *[np.c_[-loss.evaluate(x[:-1])[1], -scale] for loss in nominal],
                          *[np.c_[-loss.evaluate(x[:-1])[1], np.zeros(5)] for loss in stress]))

    solution = minimize(value, np.zeros(n + 1), jac=jac, method="SLSQP",
                        bounds=[(0., .35)] * n + [(0., 8.)],
                        constraints={"type": "ineq", "fun": constraints, "jac": constraint_jac},
                        options={"maxiter": 450, "ftol": 1e-12})
    half = len(names)
    weights = dict(zip(names, (solution.x[:half] - solution.x[half:-1]).tolist()))
    changes = {base.label(o): blend.evaluate_window(w, blend.calc(w, bank[o], weights)) for o, w in windows.items()}
    eligible = bool(solution.success and constraints(solution.x).min() >= -1e-8
                    and all(blend.previous.strict(row) for row in changes.values()))
    return {"eligible": eligible, "weights": weights, "objective": float(solution.fun),
            "guaranteed_fitting_margin_pct": base.keyed(100 * scale * solution.x[-1]),
            "status": str(solution.message), "fitting": changes}


def fit(output, floor):
    windows, _ = blend.load(blend.FIT)
    assemble = combined_bank if floor else residual_bank
    bank = {o: assemble(w, windows) for o, w in windows.items()}
    if floor:
        choices = {name: fit_floor(windows, bank, strict)
                   for name, strict in (("balanced_floor", False), ("stress_floor", True))}
    else:
        choices = {name: blend.fit(windows, bank, strict)
                   for name, strict in (("residual", False), ("residual_stress", True))}
    picked = min((name for name, row in choices.items() if row["eligible"]),
                 key=lambda name: choices[name]["objective"], default=None)
    base.write_json(output, {"method_sha256": source_hash(), "fit_origins": [861, 1150],
                             "auxiliary_weekday_rows": [288, 571], "chosen_before_1439": picked,
                             "floor": floor, "arms": choices})
    for name, trial in choices.items():
        print(name, trial["eligible"], trial["status"], trial["objective"])
        print({o: [round(v, 6) for v in row["error_change_pct"].values()] for o, row in trial["fitting"].items()})
    print("Frozen", picked, base.phase.digest(output))


def evaluate(selection):
    lock = base.read_json(selection)
    if lock["method_sha256"] != source_hash():
        raise ValueError("Frozen residual method changed")
    full, _ = blend.load((base.EARLY, *base.ORIGINS))
    fitting = {o: full[o] for o in blend.FIT}
    windows = {o: full[o] for o in base.ORIGINS}
    assemble = combined_bank if lock["floor"] else residual_bank
    bank = {o: assemble(w, fitting) for o, w in windows.items()}
    y = np.concatenate([w.truth for w in windows.values()])
    p = np.concatenate([w.incumbent for w in windows.values()])
    trials = {}
    for name, arm in lock["arms"].items():
        predictions = {o: blend.calc(w, bank[o], arm["weights"]) for o, w in windows.items()}
        changes = {base.label(o): blend.evaluate_window(w, predictions[o]) for o, w in windows.items()}
        for o in base.DEV:
            if changes[base.label(o)] != arm["fitting"][base.label(o)]:
                raise ValueError("Frozen residual fitting scores changed")
        pool = base.change(y, p, np.concatenate(list(predictions.values())))
        trials[name] = {"all_five_each_window": all(blend.previous.strict(row) for row in changes.values()),
                        "windows": changes, "pool": pool}
        print(name, trials[name]["all_five_each_window"], {o: [round(v, 6) for v in r["error_change_pct"].values()]
                                                            for o, r in changes.items()})
        print("pooled", pool["new"], pool["error_change_pct"])
    picked = lock["chosen_before_1439"]
    accepted = picked is not None and trials[picked]["all_five_each_window"]
    report = {"selection_sha256": base.phase.digest(selection), "chosen_before_1439": picked,
              "release": picked if accepted else "incumbent", "official_second_guarded": base.keyed(blend.SECOND),
              "official_metric_records": base.keyed(blend.RECORD), "source": blend.BEST_SOURCE,
              "arms": trials, "formal": None}
    if accepted:
        loaded, template = blend.load((base.FINAL,))
        final = loaded[base.FINAL]
        arr = blend.calc(final, assemble(final, fitting), lock["arms"][picked]["weights"])
        file = selection.parent / FILE
        pd.DataFrame(arr, index=template.index, columns=template.columns).to_csv(
            file, float_format="%.12f", lineterminator="\n")
        read = pd.read_csv(file, index_col=0)
        if read.shape != (289, 30) or not read.index.equals(template.index) or not read.columns.equals(template.columns):
            raise ValueError("Invalid test CSV schema")
        np.testing.assert_allclose(read.to_numpy(), arr, rtol=1e-14, atol=1e-9)
        report["formal"] = {"file": file.name, "sha256": base.phase.digest(file), "origin": 1728,
                            "rows": len(read), "csv_columns": read.shape[1] + 1, "scored": False}
    base.write_json(selection.parent / "evaluation.json", report)
    print("Release", report["release"], report["formal"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "floor-select", "evaluate"))
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selection = args.output / "selection.json"
    if args.stage != "evaluate":
        if selection.exists():
            raise FileExistsError(selection)
        fit(selection, floor=args.stage == "floor-select")
    else:
        evaluate(selection)


if __name__ == "__main__":
    main()
