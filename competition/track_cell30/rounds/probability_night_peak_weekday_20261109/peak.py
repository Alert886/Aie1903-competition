"""Diagnose and refine Cell30 night and extreme peaks with a sealed Sunday."""

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
FLOW = HERE.parent / "flow_band_training_weekday_20261109"
sys.path.insert(0, str(FLOW))
import experiment as flow


base = flow.base
RESULTS = HERE / "results"
OFFICIAL = "https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-second-guarded-official-20261108"
PROBABILITY_SOURCE = "https://github.com/Alert886/Aie1903-competition/tree/3278661db155661d12dc919d063ab49f7fab47d0/competition/track_cell30/rounds/flow_band_training_weekday_20261109"
CSV = "cell30_WEEKDAY_NIGHT_SPIKE_TEST_1728.csv"
LIMIT = .85
ARMS = (("night", "night", True, False), ("spike", "spike", True, False),
        ("recurrence", "spike", False, False), ("joint", "joint", True, False),
        ("joint_stress", "joint", True, True))
GUARDED_ARMS = (("guarded_night", "guard_night", True, True),
                ("guarded_joint", "guard_joint", True, True))


@dataclass
class Case:
    window: object
    probability: np.ndarray
    conditional: dict


def baseline_lock():
    prior = FLOW / "results/conditional"
    path = prior / "selection.json"
    lock = base.read_json(path)
    report = base.read_json(prior / "evaluation.json")
    if lock["method_sha256"] != flow.source_hash() or report["selection_sha256"] != base.phase.digest(path):
        raise ValueError("Frozen probability source changed")
    return {"weights": lock["arms"]["probability_shrunk"]["weights"],
            "windows": report["arms"]["probability_shrunk"]["windows"], "sha256": base.phase.digest(path)}


def assemble(w, history, lock):
    banks, _ = flow.conditional_banks(w, history)
    conditional = banks["probability_shrunk"]
    p = flow.predict(w, conditional, lock["weights"])
    if w.origin in base.ORIGINS:
        expected = lock["windows"][base.label(w.origin)]["new"]
        np.testing.assert_allclose(base.scores(w.truth, p), list(expected.values()), rtol=1e-12)
    return Case(w, p, conditional)


def diagnose(output):
    lock = baseline_lock()
    history, template = flow.incumbent.load((base.EARLY, *base.ORIGINS))
    c = assemble(history[base.CHECK], history, lock)
    w = c.window
    y, p, incumbent = w.truth, c.probability, w.incumbent
    error, old_error = p - y, incumbent - y
    squared, old_squared = error ** 2, old_error ** 2
    denominator = squared.sum()
    rms, old_rms = (np.sqrt(np.mean(v)) for v in (squared, old_squared))
    units = y.size * (rms + old_rms)
    phase = np.broadcast_to(w.snapshot["phase"][:, None], y.shape)
    slots = np.broadcast_to(w.snapshot["minutes"][:, None], y.shape)
    cell = np.broadcast_to(np.arange(y.shape[1]), y.shape)
    day = pd.Timestamp("2024-12-02") + pd.to_timedelta((w.origin + np.arange(len(y))) * 5, unit="min")

    def group(mask):
        if not np.any(mask):
            return {"points": 0, "squared_error_share_pct": 0., "rmse_gap_contribution": 0.}
        return {"points": int(mask.sum()), "squared_error_share_pct": float(100 * squared[mask].sum() / denominator),
                "rmse_gap_contribution": float((squared[mask] - old_squared[mask]).sum() / units),
                "bias": float(error[mask].mean()), "rmse_within_group": float(np.sqrt(squared[mask].mean())),
                "underprediction_sse_pct_within_group": float(100 * squared[mask & (error < 0)].sum() /
                                                             max(squared[mask].sum(), 1.))}

    by_phase = {k: group(phase == i) for i, k in enumerate(base.phase.PHASES)}
    by_cell = {k: group(cell == i) for i, k in enumerate(template.columns)}
    by_half_hour = {f"{minute//60:02d}:{minute%60:02d}": group((slots >= minute) & (slots < minute + 30))
                    for minute in range(0, 1440, 30)}
    cut = (0., 3e5, 1e6, 3e6, 5e6, np.inf)
    by_actual_flow = {f"{lo:g}-{hi:g}": group((y >= lo) & (y < hi)) for lo, hi in zip(cut, cut[1:])}
    by_forecast_flow = {f"{lo:g}-{hi:g}": group((p >= lo) & (p < hi)) for lo, hi in zip(cut, cut[1:])}
    combos = {f"{k}/{name}": group((phase == i) & (cell == j))
              for i, k in enumerate(base.phase.PHASES) for j, name in enumerate(template.columns)}
    top = []
    for index in np.argsort(squared.ravel())[-12:][::-1]:
        i, j = np.unravel_index(index, y.shape)
        top.append({"time": str(day[i]), "cell": template.columns[j], "actual": float(y[i, j]),
                    "probability": float(p[i, j]), "incumbent": float(incumbent[i, j]),
                    "squared_error_share_pct": float(100 * squared[i, j] / denominator)})
    tail = y >= 3e6
    report = {"original_origin": 1439, "period": [str(day[0]), str(day[-1])],
              "metrics_vs_incumbent": base.change(y, incumbent, p), "by_phase": by_phase,
              "by_cell": by_cell, "by_half_hour": by_half_hour, "by_true_flow": by_actual_flow,
              "by_probability_flow": by_forecast_flow, "phase_cell": combos, "top_squared_errors": top,
              "true_3m_plus": group(tail), "true_3m_plus_forecast_below_3m": group(tail & (p < 3e6)),
              "night_true_3m_plus": group((phase == 7) & tail)}
    for partition in (by_phase, by_cell, by_half_hour, by_actual_flow, by_forecast_flow, combos):
        np.testing.assert_allclose(sum(v["rmse_gap_contribution"] for v in partition.values()), rms - old_rms, atol=1e-8)
        np.testing.assert_allclose(sum(v["squared_error_share_pct"] for v in partition.values()), 100., atol=1e-10)
    base.write_json(output, report)
    for name in ("by_phase", "by_cell", "by_half_hour", "by_true_flow", "by_probability_flow", "phase_cell"):
        rows = report[name]
        for key in ("squared_error_share_pct", "rmse_gap_contribution"):
            ranked = sorted(rows.items(), key=lambda v: v[1][key], reverse=True)
            print(name, key, [(k, round(v["squared_error_share_pct"], 2), round(v["rmse_gap_contribution"], 1),
                                round(v.get("bias", 0))) for k, v in ranked[:6]])
    print("tail", report["true_3m_plus"], report["true_3m_plus_forecast_below_3m"], report["night_true_3m_plus"])
    print("top", top[:3])


def repeated_bursts(w):
    length, columns = w.history.shape
    count = (length + 287) // 288
    observed = np.arange(count * 288).reshape(count, 288, 1) < length
    raw = np.zeros((count * 288, columns))
    raw[:length] = w.history
    raw = raw.reshape(count, 288, columns)
    clock = (w.origin + np.arange(base.phase.HORIZON)) % 288
    decay = .72 ** (count - np.arange(count) - 1)
    decay = decay[:, None, None]

    def smooth(z, sigma):
        denominator = gaussian_filter1d(observed.astype(float), sigma=sigma, axis=1, mode="wrap")
        numerator = gaussian_filter1d(z, sigma=sigma, axis=1, mode="wrap")
        return numerator / np.maximum(denominator, .05)

    event = smooth((raw >= 3e6).astype(float), 8.)
    excess = smooth(np.maximum(raw - 3e6, 0.), 8.)
    broad = smooth(np.maximum(raw - 3e6, 0.), 17.)
    enough = gaussian_filter1d(observed.astype(float), sigma=8., axis=1, mode="wrap") > .3
    event = np.where(enough, event, 0.)
    excess = np.where(enough, excess, 0.)
    broad = np.where(enough, broad, 0.)
    denom = (enough * decay).sum(axis=0)
    weighted = (event * decay).sum(axis=0) / np.maximum(denom, .05)
    premium = (excess * decay).sum(axis=0) / np.maximum(denom, .05)
    recent = np.max(excess * decay, axis=0)
    recent_broad = np.max(broad * decay, axis=0)
    frequency = (event > .18).sum(axis=0)
    return {name: v[clock] for name, v in {"probability": weighted, "premium": premium, "recent": recent,
                                          "broad": recent_broad, "repeat": frequency}.items()}


def bank(c, section):
    w, p = c.window, c.probability
    s = w.snapshot
    gate = base.phase.gate
    shifted_clock = (s["minutes"][:, None] - 22 * 60) % 1440
    night = gate(shifted_clock, 0., 12.) * (1 - gate(shifted_clock, 168., 180.))
    history_mean = s["x"][..., 2] * s["scale"]
    history_median = s["x"][..., 3] * s["scale"]
    q50 = np.median([q[4] for q in w.quantiles.values()], axis=0)
    q80 = np.median([q[7] for q in w.quantiles.values()], axis=0)
    q90 = np.median([q[8] for q in w.quantiles.values()], axis=0)
    ensemble_mean = np.median([q.mean(axis=0) for q in w.quantiles.values()], axis=0)
    head = {k: w.incumbent + c.conditional[k] for k in ("mae", "rmse", "mape", "mask1", "mask2")}
    bursts = repeated_bursts(w)
    credible = gate(bursts["probability"], .06, .31)
    recurring = gate(bursts["repeat"], 1., 2.)
    strong_recent = gate(bursts["recent"], 2.2e5, 1.1e6)
    predicted = gate(q90, 2.85e6, 3.45e6) * gate(p, 1.7e6, 2.85e6)
    causal_spike = np.maximum(predicted, strong_recent * gate(bursts["broad"], 2e5, 9e5))
    upper = gate(p, 1.8e6, 3.0e6)
    high_prob = gate(s["p2"], .42, .86)
    t = np.arange(len(p))
    daylight_traffic = gate(p, 7e5, 1.6e6)
    night_bank = {
        "night_rmse": night * (head["rmse"] - p), "night_mae": night * (head["mae"] - p),
        "night_mask1": night * (head["mask1"] - p), "night_mask2": night * (head["mask2"] - p),
        "night_clock": night * (history_mean - p), "night_median": night * (history_median - p),
        "night_scale": night * .16 * p * daylight_traffic,
        "night_raise": night * high_prob * np.maximum(ensemble_mean - p, 0.),
        "night_trim": night * np.minimum(q50 - p, 0.),
        "night_advance": night * (p[np.clip(t + 3, 0, len(p) - 1)] - p),
        "night_delay": night * (p[np.clip(t - 3, 0, len(p) - 1)] - p),
    }
    spike_bank = {
        "spike_recent": strong_recent * np.minimum(.50 * bursts["recent"], .44 * p),
        "spike_repeat": recurring * credible * np.minimum(bursts["premium"], .45 * p),
        "spike_broad": strong_recent * np.minimum(.6 * bursts["broad"], .42 * p),
        "spike_above_3m": gate(p, 3e6, 3.45e6) * (head["rmse"] - p),
        "spike_conditional": causal_spike * (head["rmse"] - p),
        "spike_mean": causal_spike * (ensemble_mean - p),
        "spike_mask2": causal_spike * (head["mask2"] - p),
        "spike_supported_q80": predicted * high_prob * np.maximum(q80 - p, 0.),
        "spike_clock": causal_spike * (history_mean - p),
        "spike_trim": predicted * upper * np.minimum(q50 - p, 0.),
        "spike_night": night * causal_spike * (q80 - p),
    }
    if section.startswith("guard_"):
        low = (1 - gate(p, 2.4e5, 1.05e6)) * (1 - gate(s["p2"], .48, .85))
        middle = gate(p, 2.2e5, 5.5e5) * (1 - gate(p, 8e5, 1.65e6))
        q25 = np.median([q[2] for q in w.quantiles.values()], axis=0)
        night_bank.update({
            "night_mape": night * (head["mape"] - p),
            "night_low_pct": night * low * np.minimum(head["mape"] - p, 0.),
            "night_low_quantile": night * low * np.minimum(q25 - p, 0.),
            "night_low_history": night * low * np.minimum(s["micro"] - p, 0.),
            "night_mask1_clock": night * middle * (s["clock_mask1"] - p),
            "night_mask1_mid": night * middle * (head["mask1"] - p),
        })
    selected = {"night": night_bank, "spike": spike_bank, "joint": night_bank | spike_bank,
                "guard_night": night_bank, "guard_joint": night_bank | spike_bank}[section]
    return {name: np.clip(delta, -.40 * p, .45 * p) for name, delta in selected.items()}


def fingerprint(lock):
    return {"peak.py": base.phase.digest(Path(__file__)), "probability_selection": lock["sha256"],
            "probability_method": flow.source_hash()}


def compare(c, prediction):
    y = c.window.truth
    probability = base.change(y, c.probability, prediction)
    incumbent = base.change(y, c.window.incumbent, prediction)

    def eligible(changes):
        d = np.array(list(changes["error_change_pct"].values()))
        return d[1] < -1e-7 and np.all(np.delete(d, 1) <= 1e-10)

    return {"vs_probability": probability, "vs_incumbent": incumbent,
            "passes": bool(eligible(probability) and eligible(incumbent))}


def predict(c, directions, weights):
    if set(directions) != set(weights) or sum(abs(x) for x in weights.values()) > LIMIT + 1e-8:
        raise ValueError("Invalid frozen spike weights")
    p = c.probability + sum(weights[name] * d for name, d in directions.items())
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid spike predictions")
    return p


def fit(cases, banks, section, signed, stress):
    names = list(next(iter(banks.values())))
    count = len(names)
    losses, constraints_at, stress_losses = [], [], []
    for o, c in cases.items():
        w = c.window
        d = np.column_stack([v.ravel() for v in banks[o].values()])
        if signed:
            d = np.column_stack((d, -d))
        fitted = replace(w, incumbent=c.probability)
        losses.append(base.Loss(fitted, d))
        relative = base.scores(w.truth, w.incumbent) / base.scores(w.truth, c.probability) - 1.
        margin = np.array([.00008, .00002, .0008, .00075, .00010]) if section.startswith("guard_") else 2e-6
        constraints_at.append(np.minimum(relative, 0.) - margin)
        if stress:
            t = (w.snapshot["phase"] == 7)[:, None]
            peak = w.truth >= 3e6
            for label in (w.truth * (1 - .10 * t), w.truth * (1 - .13 * peak), w.truth * (1 + .06 * peak)):
                stress_losses.append(base.Loss(replace(fitted, truth=label), d))
    width = losses[0].columns.shape[1]
    rmse = np.array([0., 1., 0., 0., 0.])

    def value(x):
        return -x[-1] + .25 * np.mean([loss.evaluate(x[:-1])[0][1] for loss in losses])

    def jac(x):
        return np.r_[.25 * np.mean([loss.evaluate(x[:-1])[1][1] for loss in losses], axis=0), -1.]

    def constraint(x):
        return np.r_[LIMIT - x[:-1].sum(),
                     *[target - loss.evaluate(x[:-1])[0] - x[-1] * rmse for target, loss in zip(constraints_at, losses)],
                     *[.00035 - loss.evaluate(x[:-1])[0] for loss in stress_losses]]

    def derivative(x):
        return np.vstack((np.r_[-np.ones(width), 0.], *[np.c_[-loss.evaluate(x[:-1])[1], -rmse] for loss in losses],
                          *[np.c_[-loss.evaluate(x[:-1])[1], np.zeros(5)] for loss in stress_losses]))

    sol = minimize(value, np.zeros(width + 1), jac=jac, method="SLSQP",
                   bounds=[(0., .38)] * width + [(0., .15)],
                   constraints={"type": "ineq", "fun": constraint, "jac": derivative},
                   options={"maxiter": 430, "ftol": 1e-12})
    weights = sol.x[:count].copy()
    if signed:
        weights -= sol.x[count:2 * count]
    weights = dict(zip(names, weights.tolist()))
    records = {base.label(o): compare(c, predict(c, banks[o], weights)) for o, c in cases.items()}
    return {"section": section, "signed": signed, "stress": stress, "weights": weights,
            "eligible": bool(sol.success and constraint(sol.x).min() >= -1e-8
                             and all(v["passes"] for v in records.values())),
            "objective": float(sol.fun), "status": str(sol.message), "fitting": records}


def select(path, guarded=False):
    if path.exists():
        raise FileExistsError(path)
    lock = baseline_lock()
    history, _ = flow.incumbent.load((base.EARLY, *base.DEV))
    cases = {o: assemble(history[o], history, lock) for o in base.DEV}
    configs = GUARDED_ARMS if guarded else ARMS
    directions = {key: {o: bank(c, key) for o, c in cases.items()} for key in sorted({a[1] for a in configs})}
    arms = {name: fit(cases, directions[section], section, signed, stress) for name, section, signed, stress in configs}
    order = sorted((name for name, a in arms.items() if a["eligible"]), key=lambda k: arms[k]["objective"])
    base.write_json(path, {"fingerprint": fingerprint(lock), "fitting_origins": [861, 1150], "acceptance_origin": 1439,
                          "order_before_1439": order, "arms": arms})
    for name, arm in arms.items():
        print(name, arm["eligible"], arm["status"], arm["objective"],
              {o: [round(v, 6) for v in row["vs_probability"]["error_change_pct"].values()]
               for o, row in arm["fitting"].items()})
    print("Frozen", order, base.phase.digest(path))


def evaluate(path):
    original = baseline_lock()
    lock = base.read_json(path)
    if lock["fingerprint"] != fingerprint(original):
        raise ValueError("Frozen spike method changed")
    history, _ = flow.incumbent.load((base.EARLY, *base.ORIGINS))
    cases = {o: assemble(history[o], history, original) for o in base.ORIGINS}
    sections = sorted({a["section"] for a in lock["arms"].values()})
    directions = {key: {o: bank(c, key) for o, c in cases.items()} for key in sections}
    y = np.concatenate([c.window.truth for c in cases.values()])
    incumbent = np.concatenate([c.window.incumbent for c in cases.values()])
    probability = np.concatenate([c.probability for c in cases.values()])
    rows = {}
    for name, a in lock["arms"].items():
        pred = {o: predict(c, directions[a["section"]][o], a["weights"]) for o, c in cases.items()}
        scored = {base.label(o): compare(c, pred[o]) for o, c in cases.items()}
        for o in base.DEV:
            if scored[base.label(o)] != a["fitting"][base.label(o)]:
                raise ValueError("Frozen fitting scores changed")
        merged = np.concatenate(list(pred.values()))
        rows[name] = {"passes_every_window": all(v["passes"] for v in scored.values()), "windows": scored,
                      "pooled_vs_probability": base.change(y, probability, merged),
                      "pooled_vs_incumbent": base.change(y, incumbent, merged)}
        print(name, rows[name]["passes_every_window"], {o: [round(v, 6) for v in v["vs_probability"]["error_change_pct"].values()]
                                                       for o, v in scored.items()})
        print("1439 vs incumbent", scored["1439"]["vs_incumbent"]["error_change_pct"])
    chosen = next((a for a in lock["order_before_1439"] if rows[a]["passes_every_window"]), None)
    report = {"selection_sha256": base.phase.digest(path), "release": chosen or "incumbent", "arms": rows,
              "official_second_guarded": base.keyed(flow.incumbent.SECOND),
              "official_records": base.keyed(flow.incumbent.RECORD), "official_source": OFFICIAL,
              "probability_source": PROBABILITY_SOURCE, "formal": None}
    if chosen:
        final, template = flow.incumbent.load((base.FINAL,))
        c = assemble(final[base.FINAL], history, original)
        a = lock["arms"][chosen]
        p = predict(c, bank(c, a["section"]), a["weights"])
        file = path.parent / CSV
        pd.DataFrame(p, index=template.index, columns=template.columns).to_csv(file, float_format="%.12f", lineterminator="\n")
        back = pd.read_csv(file, index_col=0)
        if back.shape != (289, 30) or not back.index.equals(template.index) or not back.columns.equals(template.columns):
            raise ValueError("Invalid 1728 CSV axes")
        np.testing.assert_allclose(back.to_numpy(), p, rtol=1e-14, atol=1e-9)
        report["formal"] = {"file": file.name, "sha256": base.phase.digest(file), "original_origin": 1728,
                            "rows": len(back), "csv_columns": back.shape[1] + 1, "scored": False,
                            "changed_points": int(np.count_nonzero(p != c.probability))}
    base.write_json(path.parent / "evaluation.json", report)
    print("Release", report["release"], report["formal"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("diagnose", "select", "guarded-select", "evaluate"))
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "diagnose":
        diagnose(args.output / "diagnosis.json")
    elif args.stage == "evaluate":
        evaluate(args.output / "selection.json")
    else:
        select(args.output / "selection.json", guarded=args.stage == "guarded-select")


if __name__ == "__main__":
    main()
