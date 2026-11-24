"""Grid273 weekday walk-forward calibration with a frozen Sunday development set."""

import argparse
import hashlib
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "weighted_r70_20261109"
sys.path.insert(0, str(PREVIOUS))
from tune import R70, METRICS, WEIGHTS, build_bank, read_frame, read_inputs
from targeted_tune import V12_PATH, V12_SHA, build_directions, certificate


PRIORITY = WEIGHTS.copy()
PRIORITY[2] = 0
TARGET = 5.0
FOLDS = (
    ("Tue_early", 336, "2024-12-03 00:00", "2024-12-03 03:55"),
    ("Tue_late", 625, "2024-12-03 03:55", "2024-12-03 23:35"),
    ("Wed", 861, "2024-12-03 23:35", "2024-12-04 23:40"),
    ("Thu", 1150, "2024-12-04 23:40", "2024-12-05 23:45"),
    ("Fri_AM", 1439, "2024-12-05 23:45", "2024-12-06 12:00"),
    ("Fri_PM", 1439, "2024-12-06 12:00", "2024-12-07 00:00"),
)


def slot(index):
    return index.hour.to_numpy() * 12 + index.minute.to_numpy() // 5


def gate(value, lo, hi):
    return np.clip((value - lo) / (hi - lo), 0., 1.)


def weighted_quantile(sorted_values, sorted_weights, fraction, fallback):
    cumulative = np.cumsum(sorted_weights, axis=0)
    index = np.sum(cumulative < fraction * cumulative[-1], axis=0)
    value = np.take_along_axis(sorted_values, index[None], axis=0)[0]
    return np.where(cumulative[-1] > 0, value, fallback)


def train_clock_profile(history, target_index, fallback):
    """Fit a time-of-day distribution from observed weekdays only."""
    index = pd.to_datetime(history.index)
    dates = index.normalize().unique()
    values = history.to_numpy(float)
    daily = np.zeros((len(dates), 288, values.shape[1]))
    observed = np.zeros((len(dates), 288), dtype=bool)
    day = dates.get_indexer(index.normalize())
    clock = slot(index)
    daily[day, clock] = values
    observed[day, clock] = True
    target = slot(target_index)
    offsets = np.array([-3, -1, 0, 1, 3])
    local = (target[None, :] + offsets[:, None]) % 288
    width = np.array([.55, .85, 1., .85, .55])
    age = .9 ** np.arange(len(dates) - 1, -1, -1)
    weights = observed[:, local] * age[:, None, None] * width[None, :, None]
    weights = weights.reshape(-1, len(target), 1)
    samples = daily[:, local].reshape(-1, *fallback.shape)
    total = weights.sum(axis=0)
    mean = np.divide(np.sum(samples * weights, axis=0), total, out=fallback.copy(), where=total > 0)
    order = np.argsort(samples, axis=0)
    sorted_values = np.take_along_axis(samples, order, axis=0)
    sorted_weights = np.take_along_axis(np.broadcast_to(weights, samples.shape), order, axis=0)
    median = weighted_quantile(sorted_values, sorted_weights, .5, fallback)
    high = weighted_quantile(sorted_values, sorted_weights, .75, fallback)
    relative = sorted_weights / np.maximum(sorted_values, 1.)
    micro = weighted_quantile(sorted_values, relative * (sorted_values > 0), .5, fallback)
    mask1 = weighted_quantile(sorted_values, relative * (sorted_values >= 1e4), .5, fallback)
    mask2 = weighted_quantile(sorted_values, relative * (sorted_values >= 1e5), .5, fallback)
    low_rate = np.divide(np.sum(weights * (samples < 200.), axis=0), total,
                         out=np.zeros_like(fallback), where=total > 0)
    return mean, median, high, micro, mask1, mask2, low_rate


def train_residual_profile(history, historical_anchor, target_index, anchor):
    """Estimate a shrunk grid/hour bias from completed forecast-label pairs."""
    raw = history.to_numpy(float)
    index = pd.to_datetime(history.index)
    supported = np.isfinite(historical_anchor) & (historical_anchor >= 2e4)
    scale = np.maximum(np.nan_to_num(historical_anchor), 1e5)
    ratio = np.clip((raw - np.nan_to_num(historical_anchor)) / scale, -.65, 1.35)
    hour = index.hour.to_numpy()
    age = (index[-1].normalize() - index.normalize()).days.to_numpy()
    recency = (.88 ** age)[:, None]
    forecasts = {}
    # Smooth across adjacent hours, with one pseudo-hour of zero bias.
    for h in np.unique(target_index.hour):
        distance = np.abs(hour - h)
        distance = np.minimum(distance, 24 - distance)
        active = distance <= 1
        weight = supported[active] * recency[active] * np.where(distance[active, None] == 0, 1., .35)
        r = ratio[active]
        if not len(r):
            forecasts[h] = np.zeros((3, raw.shape[1]))
            continue
        order = np.argsort(r, axis=0)
        values = np.take_along_axis(r, order, axis=0)
        aligned = np.take_along_axis(weight, order, axis=0)
        n = weight.sum(axis=0)
        median = weighted_quantile(values, aligned, .5, 0.) * n / (n + 12)
        average = np.sum(r * weight, axis=0) / (n + 16)
        y = raw[active]
        masked = weight * (y >= 1e4) * (1e4 / np.maximum(y, 1e4))
        m = masked.sum(axis=0)
        relative = weighted_quantile(values, np.take_along_axis(masked, order, axis=0), .5, 0.)
        forecasts[h] = np.array([median, average, relative * m / (m + 5)])
    ratios = np.stack([forecasts[h] for h in target_index.hour], axis=1)
    return ratios * np.maximum(anchor, 1e5)


def train_peak_shift(history, historical_anchor, anchor):
    """Learn a small, regularized clock shift using only past evening forecasts."""
    offsets = np.array([-4, -2, 0, 2, 4])
    clock = pd.to_datetime(history.index)
    values = history.to_numpy(float)
    i = np.arange(len(clock))
    i = i[(i >= 4) & (i < len(clock) - 4) & (clock.hour >= 18) & (slot(clock) < 284)]
    if not len(i):
        return np.zeros_like(anchor)
    shifted = historical_anchor[i[None, :] + offsets[:, None]]
    keep = np.isfinite(shifted).all(axis=0) & (historical_anchor[i] >= 5e5)
    counts = keep.sum(axis=0)
    loss = np.where(keep, np.abs(shifted - values[i]), 0.)
    mean = loss.sum(axis=1) / np.maximum(counts, 1)
    rms = np.sqrt(np.square(loss).sum(axis=1) / np.maximum(counts, 1))
    risk = .65 * mean + .35 * rms
    preferred = np.argmin(risk + 1800. * abs(offsets[:, None]), axis=0)
    before = risk[2]
    after = np.take_along_axis(risk, preferred[None, :], axis=0)[0]
    confidence = gate((before - after) / np.maximum(before, 1.), .008, .05)
    confidence *= counts / (counts + 48.)
    target = np.arange(len(anchor))[:, None] + offsets[preferred][None, :]
    admissible = (target >= 0) & (target < len(anchor))
    shifted_forecast = np.take_along_axis(anchor, np.clip(target, 0, len(anchor) - 1), axis=0)
    return admissible * confidence * (shifted_forecast - anchor)


@dataclass
class Block:
    name: str
    anchor: np.ndarray
    truth: np.ndarray | None
    timestamp: pd.DatetimeIndex
    dirs: dict
    audit: dict


def make_block(name, history, historical_anchor, timestamps, anchor, peak, truth):
    mean, median, high, micro, mask1, mask2, low_rate = train_clock_profile(history, timestamps, anchor)
    minute = slot(timestamps)[:, None] * 5
    late = gate(minute, 20 * 60 + 30, 22 * 60)
    shoulder = gate(minute, 17 * 60, 19 * 60) * (1. - late)
    night = late + .30 * shoulder
    high_flow = gate(anchor, 2e5, 8e5)
    crest = gate(anchor, 6e5, 2e6)
    # Estimate high-flow amplitude separately from low and mid-flow calibration.
    clock_up = np.clip(.65 * mean + .35 * high - anchor, 0, .85 * anchor)
    clock_mix = np.clip(.65 * mean + .35 * median - anchor, -.45 * anchor, .85 * anchor)
    late_clock = night * high_flow * clock_up
    late_scale = night * high_flow * .24 * anchor
    core_clock = high_flow * np.clip(clock_mix, -.25 * anchor, .35 * anchor)
    crest_clock = crest * np.maximum(core_clock, 0.)
    peak_family = np.clip(peak - anchor, -.30 * anchor, .55 * anchor)
    mid = gate(anchor, 700., 7000.) * (1. - gate(anchor, 2.5e5, 7e5))
    mid2 = gate(anchor, 5e4, 1.5e5) * (1. - gate(anchor, 3.5e5, 9e5))
    mask_low = mid * np.clip(mask1 - anchor, -.55 * anchor, .6 * anchor)
    mask_high = mid2 * np.clip(mask2 - anchor, -.4 * anchor, .45 * anchor)
    relative_mean = mid * np.clip(.50 * mean + .50 * median - anchor, -.6 * anchor, .45 * anchor)
    mask_shrink = -.18 * mid * anchor
    low = 1. - gate(anchor, 400., 9000.)
    recurring = gate(low_rate, .45, .90) * (1. - gate(anchor, 8e4, 7e5))
    safe_low = (low + (1. - low) * recurring) * np.minimum(np.maximum(micro, 1.) - anchor, 0.)
    residual_mae, residual_peak, residual_mask = train_residual_profile(
        history, historical_anchor, timestamps, anchor
    )
    residual_mae = gate(anchor, 2e4, 1.5e5) * np.clip(residual_mae, -.23 * anchor, .28 * anchor)
    residual_peak = night * high_flow * np.clip(residual_peak, 0., .70 * anchor)
    residual_mask = mid * np.clip(residual_mask, -.40 * anchor, .45 * anchor)
    phase = train_peak_shift(history, historical_anchor, anchor)
    phase = night * high_flow * np.clip(phase, -.24 * anchor, .32 * anchor)
    return Block(name, anchor, truth, timestamps, {
        "family": peak_family,
        "late_clock": late_clock,
        "late_scale": late_scale,
        "crest_clock": crest_clock,
        "core_clock": core_clock,
        "mask_low": mask_low,
        "mask_high": mask_high,
        "mask_shrink": mask_shrink,
        "relative_mean": relative_mean,
        "safe_low": safe_low,
        "residual_mae": residual_mae,
        "residual_peak": residual_peak,
        "residual_mask": residual_mask,
        "phase": phase,
    }, {
        "training_first": str(history.index[0]), "training_last": str(history.index[-1]),
        "training_rows": len(history), "target_first": str(timestamps[0]),
        "target_last": str(timestamps[-1]), "target_rows": len(timestamps),
    })


def source_forecasts(tag, origin):
    folder = R70 / "predictions" / tag / str(origin)
    return tuple(np.load(folder / f"{name}.npy") for name in ("grand_pareto_5m", "peak_boost_350k"))


def training_forecasts(full, weekday):
    forward = np.full(full.shape, np.nan)
    for origin, stop in zip((336, 625, 861, 1150, 1439), (625, 861, 1150, 1439, 1728)):
        forward[origin:stop] = source_forecasts("fwd", origin)[0][:stop - origin]
    weekday_forward = forward[full.index.get_indexer(weekday.index)]
    weekday_only = np.full(weekday.shape, np.nan)
    for origin in (576, 865):
        weekday_only[origin:origin + 289] = source_forecasts("wk", origin)[0]
    return weekday_forward, weekday_only


def weekday_block(name, origin, start, stop, full, weekday, weekday_forward):
    all_times = pd.to_datetime(full.index)
    rows = np.flatnonzero((all_times >= pd.Timestamp(start)) & (all_times < pd.Timestamp(stop)))
    past = weekday.loc[pd.to_datetime(weekday.index) < pd.Timestamp(start)]
    if rows.min() < origin or rows.max() >= origin + 289:
        raise ValueError(f"R70 source forecast does not cover {name}")
    anchor, peak = (p[rows - origin] for p in source_forecasts("fwd", origin))
    block = make_block(name, past, weekday_forward[:len(past)], all_times[rows], anchor, peak,
                       full.iloc[rows].to_numpy(float))
    block.audit["R70_origin"] = origin
    return block


def special_blocks(template, weekday, sunday, weekday_forward, weekday_only):
    sunday_base, sunday_peak = source_forecasts("wk", 1440)
    sunday_block = make_block("Sunday", weekday, weekday_only, pd.to_datetime(sunday.index),
                             sunday_base[:288], sunday_peak[:288], sunday.to_numpy(float))
    r70_file = read_frame(R70 / "submissions" / "grid273_R70_SEVEN_FAMILY_GRAND_PARETO.csv")
    if not r70_file.index.equals(template.index) or not r70_file.columns.equals(template.columns):
        raise ValueError("Formal R70 format mismatch")
    _, peak = source_forecasts("fwd", 1728)
    formal = make_block("1728", weekday, weekday_forward, pd.to_datetime(template.index),
                        r70_file.to_numpy(float), peak, None)
    return sunday_block, formal


def parts(y, p):
    error = np.abs(y - p)
    masks = (y > 0, y >= 1e4, y >= 1e5)
    sums = np.array([error.sum(), np.square(error).sum(), *[
        100 * (error[mask] / y[mask]).sum() for mask in masks
    ]])
    counts = np.array([y.size, y.size, *(mask.sum() for mask in masks)])
    return sums, counts


def from_parts(sums, counts):
    values = sums / counts
    values[1] = np.sqrt(values[1])
    return values


def score_values(base, actual):
    gain = 100 * (1 - actual / base)
    return {"R70": dict(zip(METRICS, base)), "candidate": dict(zip(METRICS, actual)),
            "gain_pct": dict(zip(METRICS, gain)), "weighted_gain_pct": float(WEIGHTS @ gain),
            "priority_gain_points": float(PRIORITY @ gain)}


def correction(block, recipe):
    return training_confidence(block) * sum(weight * block.dirs[key] for key, weight in recipe.items() if weight)


def training_confidence(block):
    observed_days = block.audit["training_rows"] / 288
    return float(np.clip((observed_days - 1.75) / 2.2, .28, 1.))


def predict(block, recipe, center=None):
    return np.maximum((block.anchor if center is None else center) + correction(block, recipe), 0.)


def summarize(blocks, recipe):
    total_base, total_actual, total_counts = (np.zeros(5) for _ in range(3))
    per_fold = {}
    for block in blocks:
        baseline, counts = parts(block.truth, block.anchor)
        after, _ = parts(block.truth, predict(block, recipe))
        total_base += baseline
        total_actual += after
        total_counts += counts
        per_fold[block.name] = score_values(from_parts(baseline, counts), from_parts(after, counts))
    return score_values(from_parts(total_base, total_counts), from_parts(total_actual, total_counts)), per_fold


def recipes():
    """Separate peak lift, daytime shape and denominator-sensitive corrections."""
    nights = ({}, {"late_clock": .8}, {"late_scale": 1.}, {"late_clock": .6, "late_scale": .55},
              {"late_scale": 1.75}, {"late_clock": .55, "residual_peak": .6},
              {"residual_peak": .45}, {"residual_peak": .7}, {"residual_peak": 1.},
              {"residual_peak": 1.35})
    cores = ({}, {"family": 1.}, {"family": 1.5, "crest_clock": .4},
             {"family": .8, "core_clock": .65}, {"residual_mae": .65},
             {"residual_mae": .55, "family": .65})
    masks = ({}, {"mask_low": .65, "mask_high": .25}, {"mask_shrink": 1., "mask_high": .25},
             {"relative_mean": .45, "mask_high": .25}, {"mask_low": .3, "mask_shrink": 1.1},
             {"mask_low": .65, "residual_mask": .45}, {"mask_low": .75},
             {"mask_low": .95})
    for peak, core, mask in itertools.product(nights, cores, masks):
        yield {**peak, **core, **mask, "safe_low": .85}
    for peak_weight, phase_weight, mask_weight, family_weight in itertools.product(
        (.45, .7, 1.), (.5, 1.), (.5, .75), (0., .65)
    ):
        yield {"residual_peak": peak_weight, "phase": phase_weight, "mask_low": mask_weight,
               "family": family_weight, "safe_low": .85}


def previous_predictions(full, weekday, sunday, template):
    path = PREVIOUS / "results" / "targeted_search.json"
    frozen = json.loads(path.read_text(encoding="utf-8"))["selected"]
    if hashlib.sha256(V12_PATH.read_bytes()).hexdigest() != V12_SHA:
        raise ValueError("Official V12 file changed")
    official = read_frame(V12_PATH)
    if not official.index.equals(template.index) or not official.columns.equals(template.columns):
        raise ValueError("Official V12 timestamp/grid mismatch")
    bank_args = full.to_numpy(float), weekday.to_numpy(float), sunday.to_numpy(float)
    outputs, references = {}, {}
    with np.load(PREVIOUS / "teammate_aligned.npz") as cached, np.load(R70 / "empirical_fwd_cache.npz") as empirical:
        for origin in (861, 1150, 1439, 1728):
            bank = {name: cached[f"{origin}_{name}"]
                    for name in ("R70", "GPU1", "V2", "V3", "V4", "V5", "R8", "V12")}
            if origin == 1728:
                np.testing.assert_allclose(bank["V12"], official.to_numpy(float), atol=1e-7, rtol=0)
                bank["V12"] = official.to_numpy(float)
            references[origin] = bank["V12"]
            own = build_bank(origin, *bank_args)
            recipe = frozen["recipe"]
            mask = ({key: empirical[f"{origin}_{key}"] for key in ("masked1e4", "masked1e5")}
                    if recipe["use_mask_prior"] else {})
            dirs, names, _ = build_directions(bank["V12"], bank, own, recipe["down"], recipe["up"],
                                               recipe["focused"], recipe["use_crash"], mask)
            coef = np.array([frozen["coefficients"][name] for name in names])
            outputs[origin] = np.maximum(bank["V12"] + dirs @ coef, 0.)
    previous_csv = PREVIOUS / "results" / frozen["formal_csv"]
    if hashlib.sha256(previous_csv.read_bytes()).hexdigest() != frozen["formal_sha256"]:
        raise ValueError("The previous candidate identity changed")
    np.testing.assert_allclose(outputs[1728], read_frame(previous_csv).to_numpy(), atol=1e-8, rtol=1e-14)
    return outputs, references


def overlay(block, center, recipe, restore, adapt, reference):
    r70 = block.anchor
    # Retain the previous candidate's extreme-drop signal. Restore part of the
    # middle band only where the old candidate stays reasonably near R70.
    safe = gate(center / np.maximum(r70, 1.), .40, .68)
    middle = gate(r70, 5000., 2e4) * (1. - gate(r70, 3e5, 8e5))
    change = correction(block, recipe)
    if adapt:
        evening_peak = gate(slot(block.timestamp)[:, None], 20 * 12, 22 * 12) * gate(r70, 3e5, 8e5)
        headroom = np.minimum(np.maximum(center - r70, 0.), np.maximum(change, 0.))
        change -= adapt * evening_peak * headroom
    # Allow upward corrections for masked risk while preserving a pointwise
    # guard against restoring an arbitrarily large value at a V12 micro-point.
    return np.clip(center + change + restore * training_confidence(block) * middle * safe * (r70 - center),
                   0., 2. * reference)


def eval_overlay(block, old, prediction):
    bs, n = parts(block.truth, block.anchor)
    prior, _ = parts(block.truth, old)
    current, _ = parts(block.truth, prediction)
    row = score_values(from_parts(bs, n), from_parts(current, n))
    row["vs_previous"] = score_values(from_parts(prior, n), from_parts(current, n))["gain_pct"]
    return row


def night_score(block, forecast, center):
    active = (block.timestamp.hour >= 22)[:, None] & (block.anchor >= 5e5)
    target = block.truth[active]
    before = np.abs(center[active] - target)
    after = np.abs(forecast[active] - target)
    return {"n": int(active.sum()), "before_MAE": float(before.mean()), "after_MAE": float(after.mean()),
            "before_RMSE": float(np.sqrt(np.mean(before**2))),
            "after_RMSE": float(np.sqrt(np.mean(after**2)))}


def run_overlay(output, controls, full, template, weekday, sunday, weekday_forward, sunday_block, formal):
    previous, references = previous_predictions(full, weekday, sunday, template)
    blocks = {
        origin: weekday_block(str(origin), origin, full.index[origin],
                              pd.Timestamp(full.index[origin]) + pd.Timedelta(minutes=5 * 289),
                              full, weekday, weekday_forward)
        for origin in (861, 1150, 1439)
    }
    candidates = []
    for control in controls:
        recipe = control["recipe"]
        if len(recipe) < 2:
            continue
        # Sunday never receives the old stack, which has no weekday-only replay.
        sunday_row = control["Sunday"]
        if sunday_row["gain_pct"]["MAPE"] < 0:
            continue
        for restore, adapt in itertools.product((0., .35), (0., .65)):
            rows = {origin: eval_overlay(b, previous[origin], overlay(
                        b, previous[origin], recipe, restore, adapt, references[origin]))
                    for origin, b in blocks.items()}
            if not all(row["gain_pct"]["MAPE"] >= 0 for row in rows.values()):
                continue
            proposed = overlay(formal, previous[1728], recipe, restore, adapt, references[1728])
            proof = certificate(proposed, references[1728])
            if proof["passes"]:
                candidates.append({"recipe": recipe, "restore_middle": restore, "adapt_peak": adapt, "aligned": rows,
                                   "sunday_layer_only": sunday_row, "weekday_control": control,
                                   "certificate": proof})
    if not candidates:
        raise RuntimeError("No candidate met the MAPE guard")

    def rank(candidate):
        check = candidate["aligned"][1439]
        gains, prior = check["gain_pct"], check["vs_previous"]
        return (
            check["weighted_gain_pct"] >= TARGET and gains["MAPE_ge_10000"] >= 0
            and min(prior["MAE"], prior["RMSE"]) >= 0,
            min(row["weighted_gain_pct"] for row in candidate["aligned"].values()) >= TARGET,
            sum(check["vs_previous"][name] for name in ("MAE", "RMSE", "MAPE_ge_10000")),
            check["priority_gain_points"],
        )

    chosen = max(candidates, key=rank)
    recipe, restore, adapt = chosen["recipe"], chosen["restore_middle"], chosen["adapt_peak"]
    export = overlay(formal, previous[1728], recipe, restore, adapt, references[1728])
    result = pd.DataFrame(export, index=template.index, columns=template.columns)
    path = output / "grid273_R70_NIGHT_PEAK_WALKFORWARD_1728.csv"
    result.to_csv(path, float_format="%.12f")
    check = read_frame(path)
    if not check.index.equals(template.index) or not check.columns.equals(template.columns):
        raise ValueError("Formal export changed the test format")
    np.testing.assert_allclose(check.to_numpy(), export, rtol=1e-14, atol=1e-9)
    chosen["certificate"] = certificate(check.to_numpy(), references[1728])
    if not chosen["certificate"]["passes"]:
        raise ValueError("Final CSV failed MAPE check")
    chosen["formal_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    last = blocks[1439]
    selected_last = overlay(last, previous[1439], recipe, restore, adapt, references[1439])
    chosen["night_peak_1439"] = night_score(last, selected_last, previous[1439])
    chosen["night_peak_sunday_layer_only"] = night_score(sunday_block, predict(sunday_block, recipe), sunday_block.anchor)
    chosen["strict_weekday_layer_only"], chosen["strict_weekday_folds"] = summarize(
        [weekday_block(*spec, full, weekday, weekday_forward) for spec in FOLDS], recipe
    )
    (output / "selected.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print(json.dumps({k: chosen[k] for k in ("recipe", "restore_middle", "aligned",
                     "sunday_layer_only", "night_peak_1439", "certificate")}), flush=True)
    print(f"Eligible overlays: {len(candidates)}; selected {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    full, template, weekday, sunday = read_inputs()
    weekday_forward, weekday_only = training_forecasts(full, weekday)
    folds = [weekday_block(*spec, full, weekday, weekday_forward) for spec in FOLDS]
    sunday_block, formal = special_blocks(template, weekday, sunday, weekday_forward, weekday_only)
    controls = []
    for recipe in recipes():
        pooled, per_fold = summarize(folds, recipe)
        sunday_score, _ = summarize([sunday_block], recipe)
        controls.append({"recipe": recipe, "weekday": pooled, "Sunday": sunday_score, "folds": per_fold})
    payload = {"folds": {b.name: b.audit for b in folds}, "sunday": sunday_block.audit,
               "trials": controls, "weights": dict(zip(METRICS, WEIGHTS))}
    (args.output / "weekday_trials.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    eligible = [r for r in controls if r["weekday"]["gain_pct"]["MAPE"] >= 0 and
                r["Sunday"]["gain_pct"]["MAPE"] >= 0]
    if eligible:
        best = max(eligible, key=lambda r: r["weekday"]["priority_gain_points"])
        print("Best standalone", json.dumps({k: best[k] for k in ("recipe", "weekday", "Sunday")}), flush=True)
    run_overlay(args.output, controls, full, template, weekday, sunday, weekday_forward, sunday_block, formal)


if __name__ == "__main__":
    main()
