"""Fit stable, bounded Cell30 corrections from the earlier weekday windows."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
AFFINE = HERE.parent / "guarded_affine_weekday_20261109"
sys.path.insert(0, str(AFFINE))
import study as base


FIT = (base.EARLY, *base.DEV)
REPORT = HERE / "results"
CSV = "cell30_STABLE_CELL_WEEKDAY_TEST_1728.csv"
METRICS = base.METRICS


def basis(w, stress=False):
    p = w.incumbent
    s = w.snapshot
    center = np.maximum(np.median(w.history, axis=0), 1.)
    gate = base.phase.gate
    ratio = p / center
    upper = gate(ratio, 1., 1.8)
    lower = 1 - gate(ratio, .55, 1.05)
    low = 1 - gate(p, 4e5, 1.15e6)
    high = gate(p, 1.25e6, 2.6e6)
    night = np.mean([base.phase.phase_id((s["minutes"] + step) % 1440) == 7
                     for step in (-10, -5, 0, 5, 10)], axis=0)[:, None]
    profile = s["x"][..., 2] * s["scale"]
    typical = np.median([q[4] for q in w.quantiles.values()], axis=0)
    mean = w.heads["shared"]["mean"]
    tail = np.median([q[7] for q in w.quantiles.values()], axis=0)
    masks = (gate(p, .40e6, .85e6) * (1 - gate(p, 1.4e6, 2.8e6)), gate(p, .8e6, 1.8e6))
    target = {
        "level": p,
        "low_flow": p * low,
        "high_flow": p * high,
        "night": p * night,
        "night_tail": p * night * upper,
        "relative_peak": p * upper,
        "relative_trough": p * lower,
        "contrast": p * (upper - lower),
        "clock_mean": (profile - p) * 2.,
        "shared_mean": (mean - p) * 2.,
        "family_median": (typical - p) * 2.,
        "tail": (tail - p) * high,
        "clock_ape": (s["micro"] - p) * low,
        "clock_mask1": (s["clock_mask1"] - p) * masks[0] * 2.,
        "clock_mask2": (s["clock_mask2"] - p) * masks[1] * 2.,
    }
    if stress:
        age = np.arange(len(p))[:, None] / (len(p) - 1)
        dispersion = np.median([q[7] - q[1] for q in w.quantiles.values()], axis=0) / np.maximum(p, 1.)
        trusted = 1 - gate(dispersion, .4, 1.)
        pred_scale = np.maximum(p, 1.)
        weekday_support = gate(profile / pred_scale, 1.04, 1.40)
        target.update({
            "night_bounded": np.minimum(p, 1.5e6) * night,
            "early_night": p * night * (1 - gate(age, .10, .48)),
            "trusted_night_peak": p * night * upper * trusted * weekday_support,
            "supported_upper": p * upper * trusted * weekday_support,
            "low_disagreement": p * low * gate(dispersion, .45, 1.25),
            "median_pull": 3 * (typical - p) * (1 - upper),
            "high_residual": 3 * (mean - p) * high * trusted,
        })
    return {name: np.clip(delta, -p, p) for name, delta in target.items()}


def per_cell(y, p):
    e = abs(p - y)
    ae = np.divide(e, y, out=np.zeros_like(e), where=y > 0)
    masked = [np.divide((ae * m).sum(axis=0), m.sum(axis=0),
                        out=np.full(y.shape[1], np.nan), where=m.sum(axis=0) >= 20)
              for m in (y > 0, y >= base.TRACK.mask1, y >= base.TRACK.mask2)]
    return np.vstack((e.mean(axis=0), np.sqrt(np.mean(e ** 2, axis=0)), *masked)).T


def lock_source():
    return {"run": base.phase.digest(Path(__file__)), "weekday_loader": base.phase.digest(AFFINE / "study.py")}


def fit_stable(windows, method):
    rows = list(windows.values())
    basis_by_window = [basis(w) for w in rows]
    histories = [(w.truth, w.incumbent[:len(w.truth)]) for w in rows]
    before = np.array([per_cell(y, p) for y, p in histories])
    directions = []
    gains = []
    for name in basis_by_window[0]:
        for amount in (-.06, -.03, .03, .06):
            directions.append((name, amount))
            after = np.array([per_cell(y, p + amount * options[name][:len(y)])
                              for (y, p), options in zip(histories, basis_by_window)])
            gains.append(1. - after / before)
    # axes: expert, weekday, Cell, metric
    gains = np.asarray(gains)
    if method == "all_days":
        eligible = (gains >= -1e-12).all(axis=(1, 3))
    else:
        # Tuesday has only a one-day prefix. Require its total local gain to remain positive.
        eligible = (gains[:, 1:] >= -1e-12).all(axis=(1, 3)) & (gains[:, 0].mean(axis=-1) >= 0.)
    score = .7 * gains[:, 1:, :, :2].mean(axis=-1).min(axis=1) + .3 * gains[:, 1:, :, 2:].mean(axis=(1, 3))
    score = np.where(eligible & (score > 0), score, -np.inf)
    choices = {}
    for col, k in enumerate(score.argmax(axis=0)):
        if np.isfinite(score[k, col]):
            name, amount = directions[k]
            choices[str(col)] = {"expert": name, "weight": amount}
    return choices


def fit_stress(windows, method):
    rows = list(windows.values())
    bases = [basis(w, stress=True) for w in rows]
    cases = []
    for w in rows:
        y = w.truth
        p = w.incumbent[:len(y)]
        minutes = w.snapshot["minutes"][:len(y), None]
        evening = (minutes >= 20 * 60) | (minutes < 60)
        scenarios = [y, .93 * y, 1.07 * y, y * (1 - .20 * evening),
                     y[np.clip(np.arange(len(y)) - 3, 0, len(y) - 1)],
                     y[np.clip(np.arange(len(y)) + 3, 0, len(y) - 1)]]
        cases.append((p, scenarios, np.array([per_cell(actual, p) for actual in scenarios])))
    directions = []
    gains = []
    for name in bases[0]:
        for weight in (-.06, -.03, -.015, .015, .03, .06):
            directions.append((name, weight))
            predictions = [p + weight * options[name][:len(p)] for (p, _, _), options in zip(cases, bases)]
            gains.append([1. - np.array([per_cell(y, prediction) for y in scenarios]) / before
                          for (_, scenarios, before), prediction in zip(cases, predictions)])
    gain = np.array(gains)
    nominal = gain[:, :, 0]
    stressed = gain[:, :, 1:]
    valid = (nominal >= -1e-12).all(axis=(1, 3))
    weighted = .7 * stressed[..., :2].mean(axis=-1) + .3 * stressed[..., 2:].mean(axis=-1)
    lowest = weighted.min(axis=(1, 2))
    pass_rate = (stressed >= -1e-12).mean(axis=(1, 2, 4))
    real_score = .7 * nominal[:, 1:, :, :2].mean(axis=-1).min(axis=1) + .3 * nominal[:, 1:, :, 2:].mean(axis=(1, 3))
    if method == "stress_joint":
        valid &= (lowest >= -.004) & (pass_rate >= .62)
        score = real_score + .5 * lowest
    else:
        valid &= (lowest >= -.002) & (pass_rate >= .70)
        score = real_score + lowest
    score = np.where(valid & (score > 0), score, -np.inf)
    return {str(col): {"expert": directions[k][0], "weight": directions[k][1]}
            for col, k in enumerate(score.argmax(axis=0)) if np.isfinite(score[k, col])}


def forecast(w, rules):
    p = w.incumbent.copy()
    if not rules:
        return p
    columns = basis(w, stress=True)
    for idx, rule in rules.items():
        col = int(idx)
        p[:, col] += rule["weight"] * columns[rule["expert"]][:, col]
    if (p < 0).any() or not np.isfinite(p).all():
        raise ValueError("Invalid forecast")
    return p


def compare(windows, rules):
    rows = {}
    for origin, w in windows.items():
        n = len(w.truth)
        rows[base.label(origin)] = base.change(w.truth, w.incumbent[:n], forecast(w, rules)[:n])
    return rows


def strict(row):
    return all(x < -1e-7 for x in row["error_change_pct"].values())


def select(stress=False):
    path = REPORT / "selection.json"
    if path.exists():
        raise FileExistsError(path)
    windows, template = base.load_windows(FIT, with_bank=True)
    trials = {}
    for name in (("stress_joint", "stress_tail") if stress else ("all_days", "older_shrink")):
        rules = fit_stress(windows, name) if stress else fit_stable(windows, name)
        fits = compare(windows, rules)
        eligible = all(strict(fits[base.label(o)]) for o in base.DEV)
        score = min(-np.mean(list(fits[base.label(o)]["error_change_pct"].values())[:2]) for o in base.DEV)
        trials[name] = {"rules": rules, "fit": fits, "eligible": eligible, "min_core_gain_pct": float(score),
                        "cells": [template.columns[int(k)] for k in rules]}
        print(name, len(rules), eligible, {k: [round(v, 5) for v in f["error_change_pct"].values()] for k, f in fits.items()})
    eligible = [name for name, arm in trials.items() if arm["eligible"]]
    picked = max(eligible, key=lambda name: trials[name]["min_core_gain_pct"], default=None)
    base.write_json(path, {"method_sha256": lock_source(), "fit_original_origins": [861, 1150],
                           "earlier_fit_weekday_rows": [288, 571], "chosen_before_1439": picked, "arms": trials})
    print("Frozen", picked, base.phase.digest(path))


def evaluate():
    path = REPORT / "selection.json"
    lock = base.read_json(path)
    if lock["method_sha256"] != lock_source():
        raise ValueError("Frozen method changed")
    windows, _ = base.load_windows(base.ORIGINS, with_bank=True)
    y = np.concatenate([w.truth for w in windows.values()])
    p = np.concatenate([w.incumbent for w in windows.values()])
    arms = {}
    for name, model in lock["arms"].items():
        rows = compare(windows, model["rules"])
        for o in base.DEV:
            if model["fit"][base.label(o)] != rows[base.label(o)]:
                raise ValueError("Fitting scores changed")
        pred = np.concatenate([forecast(w, model["rules"]) for w in windows.values()])
        arms[name] = {"windows": rows, "pooled": base.change(y, p, pred),
                      "passes_all_windows": all(strict(row) for row in rows.values())}
        print(name, arms[name]["passes_all_windows"], {k: [round(v, 5) for v in f["error_change_pct"].values()]
                                                      for k, f in rows.items()})
        print("pooled", arms[name]["pooled"]["new"], arms[name]["pooled"]["error_change_pct"])
    picked = lock["chosen_before_1439"]
    accepted = picked is not None and arms[picked]["passes_all_windows"]
    report = {"selection_sha256": base.phase.digest(path), "chosen_before_1439": picked,
              "release": picked if accepted else "incumbent", "arms": arms, "formal": None}
    if accepted:
        final, template = base.load_windows((base.FINAL,), with_bank=True)
        output = forecast(final[base.FINAL], lock["arms"][picked]["rules"])
        file = REPORT / CSV
        pd.DataFrame(output, columns=template.columns, index=template.index).to_csv(
            file, float_format="%.12f", lineterminator="\n")
        back = pd.read_csv(file, index_col=0)
        if not back.index.equals(template.index) or not back.columns.equals(template.columns):
            raise ValueError("CSV does not match the 1728 template")
        np.testing.assert_allclose(back.to_numpy(), output, rtol=1e-14, atol=1e-9)
        report["formal"] = {"original_origin": 1728, "weekday_input_rows": base.FINAL, "rows": len(back),
                            "csv_columns": back.shape[1] + 1, "file": file.name,
                            "sha256": base.phase.digest(file), "scored": False}
    base.write_json(REPORT / "evaluation.json", report)
    print("Release", report["release"], report["formal"])


def main():
    global REPORT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "stress-select", "evaluate"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    REPORT = args.output
    REPORT.mkdir(parents=True, exist_ok=True)
    if args.stage == "evaluate":
        evaluate()
    else:
        select(stress=args.stage == "stress-select")


if __name__ == "__main__":
    main()
