"""Compare shared and eight-phase Grid273 heads with a sealed Sunday."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WEEKDAY_SHA = "3741d4054b84a8f69bb9353ab89464fa80eaa0cba35564c0f1ca3a4bf2e40306"
DEV = (576, 864)
HOLDOUT = 1152
FINAL = 1438
ORIGINS = (288, *DEV, HOLDOUT, FINAL)
HORIZON = 289
PHASES = ("凌晨", "早晨", "早高峰", "中午", "下午", "晚高峰", "晚上", "夜间高峰")
METRICS = ("MAE", "RMSE", "MAPE", "MAPE_ge_10000", "MAPE_ge_100000")
WEIGHTS = np.array([.30, .30, .10, .15, .15])
HEADS = ("median", "mean", "mask1", "mask2")
ARMS = ("fixed", "shared", "phase", "shrink")
SEED = 1903


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate(x, low, high):
    return np.clip((x - low) / (high - low), 0, 1)


def phase_id(minutes):
    return (np.searchsorted(np.array([60, 240, 420, 600, 840, 1020, 1200, 1320]),
                            minutes, side="right") - 1) % 8


def verify_phases():
    slots = np.arange(288) * 5
    np.testing.assert_array_equal(np.bincount(phase_id(slots)), (36, 36, 36, 48, 36, 36, 24, 36))
    np.testing.assert_array_equal(phase_id(np.array([0, 60, 240, 420, 600, 840, 1020, 1200, 1320, 1435])),
                                  (7, 0, 1, 2, 3, 4, 5, 6, 7, 7))


def read_inputs(weekday_path, template_path, bank_path):
    if digest(weekday_path) != WEEKDAY_SHA:
        raise ValueError("Weekday-only data identity changed")
    train = pd.read_csv(weekday_path, index_col=0)
    template = pd.read_csv(template_path, index_col=0)
    times = pd.to_datetime(train.index)
    if ((times.dayofweek >= 5).any() or train.shape != (1438, 273)
            or template.shape != (289, 273) or not template.columns.equals(train.columns)):
        raise ValueError("Invalid weekday-only train/test format")
    expected = pd.date_range(times[0], periods=len(train) + HORIZON, freq="5min")
    if not times.equals(expected[:len(train)]) or not pd.to_datetime(template.index).equals(expected[len(train):]):
        raise ValueError("Exact R70 forecast origin mismatch")
    meta_path = bank_path.with_suffix(".json")
    bank_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if bank_meta["weekday_file_sha256"] != WEEKDAY_SHA or bank_meta["bank_sha256"] != digest(bank_path):
        raise ValueError("Only the verified weekday-only forecast bank is accepted")
    for origin in ORIGINS:
        meta = bank_meta["origins"][str(origin)]
        if (meta["max_observation"] != str(times[origin - 1])
                or meta["forecast_start"] != str(expected[origin])):
            raise ValueError("Forecast bank has the wrong causal prefix")
    return train, template, bank_meta


def weighted_median(values, weights, fallback):
    order = np.argsort(values, axis=0)
    sorted_values = np.take_along_axis(values, order, axis=0)
    sorted_weights = np.take_along_axis(weights, order, axis=0)
    cumulative = np.cumsum(sorted_weights, axis=0)
    i = (cumulative < .5 * cumulative[-1]).sum(axis=0)
    out = np.take_along_axis(sorted_values, i[None], axis=0)[0]
    return np.where(cumulative[-1] > 0, out, fallback)


def same_clock(values, origin, horizon):
    slots = (origin + np.arange(horizon)) % 288
    # Collect same-clock samples and nearby slots within each observed day.
    width = np.array([.5, .8, 1., .8, .5])
    offset = np.array([-3, -1, 0, 1, 3])
    days = np.arange((origin + 287) // 288)
    indices = 288 * days[:, None, None] + (slots[None, None, :] + offset[None, :, None]) % 288
    valid = indices < origin
    sample = values[np.minimum(indices, origin - 1)].reshape(-1, horizon, values.shape[1])
    decay = .92 ** (days[-1] - days)
    w = (valid * decay[:, None, None] * width[None, :, None]).reshape(-1, horizon, 1)
    w = np.broadcast_to(w, sample.shape)
    denom = w.sum(axis=0)
    mean = (w * sample).sum(axis=0) / denom
    median = weighted_median(sample, w, mean)
    micro = weighted_median(sample, w * (sample > 0) / np.maximum(sample, 1.), np.ones_like(mean))
    p_tiny = (w * (sample <= 100.)).sum(axis=0) / denom
    p1 = (w * (sample >= 1e4)).sum(axis=0) / denom
    p2 = (w * (sample >= 1e5)).sum(axis=0) / denom
    risk_weight = w / np.maximum(sample, 1.)
    mask1 = weighted_median(sample, risk_weight * (sample >= 1e4), median)
    mask2 = weighted_median(sample, risk_weight * (sample >= 1e5), median)
    return mean, median, micro, p_tiny, p1, p2, mask1, mask2


def fourier(values, origin, horizon):
    def design(rows):
        angle = 2 * np.pi * rows / 288.
        return np.column_stack([np.ones(len(rows)), *[
            function(harmonic * angle) for harmonic in range(1, 7) for function in (np.sin, np.cos)
        ]])
    x = design(np.arange(origin))
    beta = np.linalg.solve(x.T @ x / origin + np.diag([0.] + [.01] * 12),
                           x.T @ np.log1p(values) / origin)
    signal = design(origin + np.arange(horizon)) @ beta
    return np.expm1(np.clip(signal, 0, np.log1p(3 * values.max(axis=0))))


def snapshot(raw, train, origin):
    history = train.iloc[:origin].to_numpy(float)
    mean, median, micro, p_tiny, p1, p2, mask1, mask2 = same_clock(history, origin, HORIZON)
    q = {key: raw[f"{origin}_{key}"].astype(float) for key in
         ("chronos_raw", "chronos_log", "times_raw", "times_asinh", "toto_raw", "toto_asinh", "toto_log")}
    composite = .45 * q["toto_asinh"] + .30 * q["toto_raw"] + .25 * q["times_asinh"]
    profile = fourier(history, origin, HORIZON)
    mid = (composite[4] - 3e4) / (composite[4] + 6e4)
    mix = np.clip(mid, 0, 1)
    ch45 = .5 * (q["chronos_raw"][3] + q["chronos_raw"][4])
    # R70-style fixed blend using only the new weekday forecasts.
    m3 = .50 * composite[4] + .15 * q["toto_log"][4] + .15 * ch45 + .20 * profile
    m5 = (1 - mix) * (.2 * composite[3] + .8 * composite[4]) + mix * (
        .45 * composite[4] + .15 * q["toto_log"][4] + .15 * q["chronos_raw"][4] + .25 * profile)
    base = .40 * m3 + .60 * m5
    peak = .45 * q["toto_asinh"].mean(axis=0) + .30 * q["toto_log"].mean(axis=0) + .25 * q["chronos_raw"][4]
    base += .32 * gate(base, 4e5, 3e6) * (peak - base)
    low = 1. / (1. + (base / 1200.) ** 3)
    rare_low = gate(p_tiny, .12, .65) * (1 - gate(base, 2e5, 1.5e6))
    base = np.maximum(base + (low + .7 * (1 - low) * rare_low) * np.minimum(micro - base, 0.), 1.)
    scale = np.maximum(.72 * base + .28 * mean, 1500.)
    lead = np.arange(HORIZON) / 288
    minutes = ((origin + np.arange(HORIZON)) % 288) * 5
    phases = phase_id(minutes)
    last = history[-min(len(history), 96):].mean(0)
    day = history[-min(len(history), 288):].mean(0)
    broadcast = lambda value: np.broadcast_to(value, base.shape)
    features = [
        np.log1p(base), np.log1p(scale), mean / scale, median / scale, np.log1p(micro),
        p_tiny, p1, p2, profile / scale, composite[4] / scale, composite[1] / scale, composite[7] / scale,
        broadcast(np.log1p(last) - np.log1p(day)), broadcast(np.log1p(day)),
        broadcast(np.sin(minutes[:, None] * (2 * np.pi / 1440))),
        broadcast(np.cos(minutes[:, None] * (2 * np.pi / 1440))),
        broadcast(minutes[:, None] / 1440), broadcast(lead[:, None]),
        *(quantile[4] / scale for quantile in q.values()),
        *((quantile[7] - quantile[1]) / scale for quantile in q.values()),
    ]
    return {"origin": origin, "base": base, "scale": scale, "x": np.stack(features, axis=-1).astype(np.float32),
            "minutes": minutes, "phase": phases, "p1": p1, "p2": p2, "p_tiny": p_tiny,
            "micro": micro, "clock_mask1": mask1, "clock_mask2": mask2}


def training_pairs(snapshots, train, origin):
    prior = [cutoff for cutoff in ORIGINS if cutoff < origin]
    frames = []
    for cutoff, stop in zip(prior, [*prior[1:], origin]):
        n = stop - cutoff
        snapshot = snapshots[cutoff]
        labels = train.iloc[cutoff:stop].to_numpy(float)
        phase = np.broadcast_to(snapshot["phase"][:n, None], labels.shape)
        frames.append((snapshot["x"][:n].reshape(-1, snapshot["x"].shape[-1]),
                       labels.ravel(), snapshot["scale"][:n].ravel(), phase.ravel()))
    if not frames:
        return None
    return tuple(np.concatenate(parts) for parts in zip(*frames))


def fit_one(x, y, scale, phase, name, part=None):
    if name in ("median", "mean"):
        keep = (scale >= 8e3)
        power = 1 if name == "median" else 1.7
        weight = np.minimum(scale / 1e5, 45) ** power
    else:
        lower = 1e4 if name == "mask1" else 1e5
        keep = (y >= lower) & (scale <= 5e6)
        weight = np.clip(scale / np.maximum(y, lower), .06, 10.)
    if part is not None:
        keep &= phase == part
    if keep.sum() < 256:
        return None
    config = {
        "objective": "regression" if name == "mean" else "regression_l1",
        "learning_rate": .055, "num_leaves": 17 if part is None else 8,
        "max_depth": 5 if part is None else 3, "min_data_in_leaf": 140 if part is None else 120,
        "lambda_l2": 10., "verbosity": -1, "num_threads": 4, "seed": SEED,
        "deterministic": True, "force_col_wise": True,
    }
    dataset = lgb.Dataset(x[keep], label=np.clip(y[keep] / scale[keep], 0, 8), weight=weight[keep])
    return lgb.train(config, dataset, num_boost_round=68 if part is None else 44)


def predict_head(model, snapshot, take=None):
    x, scale = snapshot["x"], snapshot["scale"]
    if take is not None:
        x, scale = x[take], scale[take]
    return np.maximum(model.predict(x.reshape(-1, x.shape[-1]), num_threads=4).reshape(scale.shape) * scale, 0)


def fit_predict(snapshots, train, origin):
    current = snapshots[origin]
    rows = training_pairs(snapshots, train, origin)
    if rows is None:
        return {arm: {name: current["base"] for name in HEADS} for arm in ARMS}, 0
    shared = {}
    for name in HEADS:
        model = fit_one(*rows, name)
        shared[name] = current["base"] if model is None else predict_head(model, current)
    phases = current["phase"]
    minutes = current["minutes"]
    weights = np.stack([np.mean([phase_id((minutes + offset) % 1440) == part
                                 for offset in (-10, -5, 0, 5, 10)], axis=0) for part in range(8)])
    grouped = {name: shared[name].copy() for name in HEADS}
    smooth = {name: np.zeros_like(shared[name]) for name in HEADS}
    for part in range(8):
        active = weights[part] > 0
        hard = phases[active] == part
        for name in HEADS:
            model = fit_one(*rows, name, part)
            estimate = shared[name][active] if model is None else predict_head(model, current, active)
            grouped[name][phases == part] = estimate[hard]
            smooth[name][active] += weights[part, active, None] * estimate
    days = len(rows[1]) / (288 * 273)
    strength = days / (days + 3.)
    shrink = {name: shared[name] + strength * (smooth[name] - shared[name]) for name in HEADS}
    return {"fixed": {name: current["base"] for name in HEADS}, "shared": shared,
            "phase": grouped, "shrink": shrink}, int(len(rows[1]))


def forecast(snapshot, heads, knobs):
    base = snapshot["base"]
    core, mean_weight, masked = knobs
    confidence = 1. - .85 * gate(snapshot["p_tiny"], .15, .75)
    core_gate = gate(base, 2.5e4, 4e5) * confidence
    core_target = (1. - mean_weight) * heads["median"] + mean_weight * heads["mean"]
    p = base + core * core_gate * np.clip(core_target - base, -.6 * base, .95 * base)
    w1 = gate(base, 2500., 8e3) * (1 - gate(base, 1e5, 3.8e5)) * gate(snapshot["p1"], .25, .8)
    w2 = gate(base, 4.5e4, 1.25e5) * (1 - gate(base, 5e5, 1.25e6)) * gate(snapshot["p2"], .25, .8)
    d1 = np.clip(heads["mask1"] - p, -.42 * p, .46 * p)
    d2 = np.clip(heads["mask2"] - p, -.33 * p, .42 * p)
    return np.maximum(p + masked * confidence * (w1 * d1 + w2 * d2), 0.)


def parts(y, p):
    error = np.abs(y - p)
    masks = (y > 0, y >= 1e4, y >= 1e5)
    return np.array([error.sum(), np.square(error).sum(), *[
        100 * (error[mask] / y[mask]).sum() for mask in masks
    ]]), np.array([y.size, y.size, *(mask.sum() for mask in masks)])


def metrics(y, p):
    sums, counts = parts(y, p)
    values = sums / counts
    values[1] = np.sqrt(values[1])
    return values


def score_rows(train, snapshots, heads, origins, arm, knobs):
    yy, pp = [], []
    per = {}
    for origin in origins:
        n = min(len(train) - origin, 288)
        y = train.iloc[origin:origin + n].to_numpy(float)
        prediction = forecast(snapshots[origin], heads[origin][arm], knobs)[:n]
        yy.append(y)
        pp.append(prediction)
        per[str(origin)] = dict(zip(METRICS, metrics(y, prediction)))
    return metrics(np.concatenate(yy), np.concatenate(pp)), per


def select(train, snapshots, heads):
    fixed = (0., 0., 0.)
    baseline, _ = score_rows(train, snapshots, heads, DEV, "fixed", fixed)
    options = list(itertools.product((.25, .5, .75, 1.), (.2, .5, .8), (0., .35, .7)))
    # Tune a common recipe with the shared arm, then vary only the phase pooling.
    trials = []
    for knobs in options:
        scores, per = score_rows(train, snapshots, heads, DEV, "shared", knobs)
        ratio = scores / baseline
        trials.append({"knobs": knobs, "scores": dict(zip(METRICS, scores)),
                       "secondary_ok": bool(np.all(ratio[2:] <= 1.01)),
                       "core_score": float(ratio[:2].mean()), "per_origin": per})
    guarded = [row for row in trials if row["secondary_ok"]]
    common = min(guarded, key=lambda row: row["core_score"])["knobs"] if guarded else (.25, .5, 0.)
    knobs_by_arm = {arm: common if arm != "fixed" else fixed for arm in ARMS}
    arms = {}
    for arm, knobs in knobs_by_arm.items():
        values, per = score_rows(train, snapshots, heads, DEV, arm, knobs)
        ratio = values / baseline
        arms[arm] = {"scores": dict(zip(METRICS, values)), "per_origin": per,
                     "secondary_ok": bool(np.all(ratio[2:] <= 1.01)),
                     "core_score": float(ratio[:2].mean()), "weighted_score": float(WEIGHTS @ ratio)}
    chosen = min((arm for arm in arms if arms[arm]["secondary_ok"]),
                 key=lambda arm: arms[arm]["core_score"])
    return {"selected_arm": chosen, "knobs_by_arm": knobs_by_arm, "arms": arms,
            "shared_knob_trials": trials, "selection_origins": DEV,
            "holdout_origin": HOLDOUT, "official_weekday_rows": FINAL}


def masked_directions(s, heads, core, trust, clock_mix):
    base = s["base"]
    p = forecast(s, heads, core)
    ordinary_safety = 1 - gate(s["p_tiny"], .025, .24)
    w1 = gate(base, 3e3, 1.15e4) * (1 - gate(base, 1.2e5, 3.5e5))
    w2 = gate(base, 4.5e4, 1.3e5) * (1 - gate(base, 4.7e5, 1.25e6))
    proposals = []
    for name, band, prior, weight in (("mask1", w1, s["clock_mask1"], s["p1"]),
                                      ("mask2", w2, s["clock_mask2"], s["p2"])):
        delta = (1 - clock_mix) * heads[name] + clock_mix * prior - p
        upward = ordinary_safety * gate(weight, trust, min(.99, trust + .25))
        proposals.append(band * (np.clip(delta, -.34 * p, 0) + upward * np.clip(delta, 0, .40 * p)))
    tiny = gate(s["p_tiny"], .045, .25) * (1 - gate(base, 1.5e5, 4e5))
    low_direction = tiny * np.minimum(np.maximum(s["micro"], 1.) - p, 0.)
    return p, *proposals, low_direction


def repaired_forecast(parts, strength):
    return np.maximum(parts[0] + sum(a * d for a, d in zip(strength, parts[1:])), 0.)


def select_mask_repair(train, snapshots, heads, lock):
    parent = lock["selected_arm"]
    core = lock["knobs_by_arm"][parent]
    baseline = np.array([lock["arms"][parent]["scores"][key] for key in METRICS])
    truth = np.concatenate([train.iloc[o:o + 288].to_numpy(float) for o in DEV])
    records = []
    for trust, clock_mix in itertools.product((.35, .6, .75), (0., .65, 1.)):
        cached = {o: masked_directions(snapshots[o], heads[o][parent], core, trust, clock_mix) for o in DEV}
        for strength in itertools.product((0., .35, .7), (0., .3, .6), (0., .15, .35)):
            pred = np.concatenate([repaired_forecast(cached[o], strength)[:288] for o in DEV])
            values = metrics(truth, pred)
            ratio = values / baseline
            ok = (np.all(ratio[:2] <= 1.005) and ratio[2] <= 1.01
                  and np.all(ratio[3:] <= 1.001) and ratio[3:].mean() < .999)
            records.append({"trust": trust, "clock_mix": clock_mix, "strength": strength,
                            "passes": bool(ok), "scores": dict(zip(METRICS, values)),
                            "mask_score": float(ratio[3:].mean()), "core_score": float(ratio[:2].mean())})
    eligible = [row for row in records if row["passes"]]
    picked = min(eligible, key=lambda row: (row["mask_score"], row["core_score"]), default=None)
    return {"parent": parent, "core": core, "selected": picked, "trials": records,
            "bank_sha256": lock["bank_sha256"], "selection_origins": DEV}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weekday", type=Path, default=ROOT / "round66_grid273_sunday_protocol_20261104/weekday_train.csv")
    parser.add_argument("--template", type=Path, default=ROOT / "portal_routes_20261031/data/grid273/grid_test.csv")
    parser.add_argument("--bank", type=Path, default=HERE / "inputs/weekday_bank.npz")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--evaluate", action="store_true", help="Read frozen settings, then evaluate Friday and export")
    stage.add_argument("--repair", action="store_true", help="Select masked repair using only the pre-Friday days")
    args = parser.parse_args()
    verify_phases()
    train, template, bank_meta = read_inputs(args.weekday, args.template, args.bank)
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = args.output / "selection.json"
    repair_path = args.output / "mask_selection.json"
    if args.evaluate or args.repair:
        chosen = json.loads(lock_path.read_text(encoding="utf-8"))
        if chosen["bank_sha256"] != bank_meta["bank_sha256"]:
            raise ValueError("The frozen bank changed")
        origins = ORIGINS if args.evaluate else (288, *DEV)
        if args.repair and repair_path.exists():
            raise FileExistsError("Masked repair selection is already frozen")
    else:
        if lock_path.exists():
            raise FileExistsError("Selection is already frozen. Use a fresh output for a declared new study.")
        origins = (288, *DEV)
    with np.load(args.bank) as raw:
        snapshots = {o: snapshot(raw, train, o) for o in origins}
    heads = {}
    audit = {}
    for origin in origins:
        if origin == 288:
            continue
        heads[origin], sample_count = fit_predict(snapshots, train, origin)
        audit[str(origin)] = {"training_targets": sample_count, "max_training_timestamp": str(train.index[origin - 1]),
                              "prefix_rows": origin}
        print(origin, "training pairs", sample_count, flush=True)
    if args.repair:
        repaired = select_mask_repair(train.iloc[:HOLDOUT], snapshots, heads, chosen)
        repaired["base_selection_sha256"] = digest(lock_path)
        repair_path.write_text(json.dumps(repaired, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"parent": repaired["parent"], "selected": repaired["selected"]}, indent=2), flush=True)
        return
    if not args.evaluate:
        chosen = select(train.iloc[:HOLDOUT], snapshots, heads)
        chosen["bank_sha256"] = bank_meta["bank_sha256"]
        chosen["training"] = audit
        lock_path.write_text(json.dumps(chosen, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({key: chosen[key] for key in ("selected_arm", "knobs_by_arm", "arms")},
                         indent=2, ensure_ascii=False), flush=True)
        return
    repair = json.loads(repair_path.read_text(encoding="utf-8")) if repair_path.exists() else None
    if repair is not None and (repair["bank_sha256"] != chosen["bank_sha256"]
                               or repair["base_selection_sha256"] != digest(lock_path)):
        raise ValueError("Masked repair does not match the frozen shared study")
    use_repair = repair is not None and repair["selected"] is not None

    def prediction(origin, arm):
        if arm == "mask_repair":
            config = repair["selected"]
            d = masked_directions(snapshots[origin], heads[origin][repair["parent"]],
                                  repair["core"], config["trust"], config["clock_mix"])
            return repaired_forecast(d, config["strength"])
        return forecast(snapshots[origin], heads[origin][arm], chosen["knobs_by_arm"][arm])

    y = train.iloc[HOLDOUT:].to_numpy(float)
    phase = snapshots[HOLDOUT]["phase"][:len(y)]
    friday, phase_scores = {}, {}
    for arm in (*ARMS, *(("mask_repair",) if use_repair else ())):
        p = prediction(HOLDOUT, arm)[:len(y)]
        friday[arm] = dict(zip(METRICS, metrics(y, p)))
        phase_scores[arm] = {PHASES[j]: dict(zip(METRICS, metrics(y[phase == j], p[phase == j])))
                             for j in range(8)}
    arm = "mask_repair" if use_repair else chosen["selected_arm"]
    formal = prediction(FINAL, arm)
    path = args.output / "grid273_WEEKDAY_PHASE_TEST_1728.csv"
    pd.DataFrame(formal, index=template.index, columns=template.columns).to_csv(path, float_format="%.12f")
    reread = pd.read_csv(path, index_col=0)
    if (not reread.index.equals(template.index) or not reread.columns.equals(template.columns)
            or not np.isfinite(reread.to_numpy()).all() or (reread.to_numpy() < 0).any()):
        raise ValueError("Invalid formal CSV")
    np.testing.assert_allclose(reread.to_numpy(), formal, rtol=1e-14, atol=1e-9)
    report = {"selected_arm_before_friday": arm, "selection_sha256": digest(lock_path),
              "mask_selection_sha256": digest(repair_path) if repair is not None else None,
              "friday": friday, "friday_by_phase": phase_scores, "training": audit,
              "formal": {"R70_origin": 1728, "weekday_input_rows": FINAL, "scored": False,
                         "file": path.name, "sha256": digest(path)}}
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"friday": friday, "formal": report["formal"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
