"""Controlled CatBoost vs LightGBM residual trees (scale_l1, control/dynamic).

Matches review_20261019/REASSESSMENT.md §三: same features/targets/weights,
only the tree algorithm changes. Anchors use Chronos/TimesFM when caches exist,
otherwise seasonal geometric (explicitly recorded).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostRegressor, Pool
from scipy.ndimage import uniform_filter1d

import round_common as rc

ROOT = rc.ROOT
FAMILIES = ["control", "dynamic"]
ALGOS = ["lightgbm", "catboost"]
STEPS = [120, 400]
SEED = 42


def absolute_weights(y, p):
    m = rc.metrics(y, p)
    w = np.full_like(y, 1 / m["MAE"]) + 100 / (y * m["MAPE"])
    for key, threshold in [("M3", 3e5), ("M6", 1e6)]:
        mask = y >= threshold
        w += mask * 100 / (y * mask.mean() * m[key])
    return w, m["RMSE"] ** 2


def matured_errors(history, origin, mode):
    pairs = {}
    for past in rc.ORIGINS:
        if past >= origin:
            break
        for h in range(min(rc.HORIZON, origin - past)):
            pairs[past + h] = (past, h)
    times = np.array(sorted(pairs), dtype=int)
    if len(times) == 0:
        return times, np.zeros((0, 217))
    preds = {p: rc.raw_anchor(history[:p], p, mode) for p in {v[0] for v in pairs.values()}}
    p = np.stack([preds[pairs[t][0]][pairs[t][1]] for t in times])
    assert times.max() < origin
    return times, np.clip(np.log1p(history[times]) - np.log1p(p), -3, 3)


def control_features(history, origin, mode):
    history = np.ascontiguousarray(history, dtype=np.float64)
    assert len(history) == origin
    if mode == "chronos_timesfm":
        c, t = rc.cache_ct("chronos", origin), rc.cache_ct("timesfm", origin)
        p = 0.5 * (c + t)
        ct_gap = np.log1p(c) - np.log1p(t)
    else:
        p = rc.seasonal_geometric(history, origin)
        c = t = p
        ct_gap = np.zeros_like(p)
    log = np.log1p(history)
    mu = log.mean(0)
    sd = np.maximum(log.std(0), 0.15)
    season = np.log1p(rc.seasonal_geometric(history, origin))
    last = np.log1p(rc.seasonal_naive(history, origin))
    phase = (origin + np.arange(rc.HORIZON)) % rc.PERIOD / rc.PERIOD * 2 * np.pi
    b = lambda a: np.broadcast_to(a, p.shape)
    lp = np.log1p(p)
    columns = [
        lp,
        b(mu),
        b(sd),
        (lp - mu) / sd,
        ct_gap,
        season - lp,
        last - lp,
        b(log[-12:].mean(0) - mu),
        b(log[-72:].mean(0) - mu),
        b(log[-288:].mean(0) - mu),
        b(log[-12:].std(0)),
        b(np.arange(rc.HORIZON)[:, None] / rc.PERIOD),
        b(np.arange(217)[None, :]),
    ]
    for k in [1, 2, 3]:
        columns.extend([b(np.sin(k * phase)[:, None]), b(np.cos(k * phase)[:, None])])
    # Match fusion_next.extra smoothing / quantile residual context (control ≈ 35).
    for size in [3, 13, 37]:
        sm = uniform_filter1d(lp, size=size, axis=0, mode="nearest")
        columns.append((sm - lp)[..., None])
    columns.append(np.gradient(lp, axis=0)[..., None])
    for count in [36, 144, 288]:
        recent = log[-count:]
        for q in [0.1, 0.5, 0.9]:
            columns.append(b(np.quantile(recent, q, axis=0))[..., None] - lp[..., None])
    bias = np.zeros(217)
    spread = np.zeros(217)
    relative = np.zeros(217)
    if origin > rc.PERIOD:
        times, err = matured_errors(history, origin, mode)
        if len(times):
            bias = np.median(err, axis=0)
            spread = np.std(err, axis=0)
            truth = history[times]
            w = np.sqrt(1 / np.maximum(truth, 1))
            relative = (w * err).sum(0) / w.sum(0)
    for a in [bias, spread, relative]:
        columns.append(b(a)[..., None])
    cols = []
    for item in columns:
        cols.append(item[..., None] if item.ndim == 2 else item)
    result = np.concatenate(cols, axis=-1).astype(np.float32)
    assert result.shape[:2] == (rc.HORIZON, 217) and np.isfinite(result).all()
    return result


def features(history, origin, family, mode):
    x = control_features(history, origin, mode)
    if family == "control":
        return x
    now = rc.raw_anchor(history, origin, mode)
    shape = now.shape
    lp = np.log1p(now)
    log = np.log1p(history)
    broadcast = lambda a: np.broadcast_to(a, shape)
    cols = [x]
    times, err = matured_errors(history, origin, mode)
    h = np.arange(1, rc.HORIZON + 1)[:, None]

    def add(a):
        cols.append(broadcast(a)[..., None])

    for count in [12, 36, 144, 288]:
        e = err[-count:]
        bias = e.mean(0) if len(e) else np.zeros(217)
        spread = e.std(0) if len(e) else np.zeros(217)
        add(bias)
        add(spread)
        add(float(bias.mean()))
        add(float(np.sqrt(np.mean(spread**2))))
        add(bias * np.exp(-h / 36))
        add(bias * np.exp(-h / 144))
    phase = np.zeros((rc.PERIOD, 217))
    counts = np.zeros(rc.PERIOD)
    for t, e in zip(times, err):
        phase[t % rc.PERIOD] += e
        counts[t % rc.PERIOD] += 1
    phase /= np.maximum(counts[:, None], 1)
    phase = uniform_filter1d(phase, size=13, axis=0, mode="wrap")
    future_phase = phase[(origin + np.arange(rc.HORIZON)) % rc.PERIOD]
    add(future_phase)
    add(future_phase.mean(1)[:, None])
    add(min(len(err) / rc.PERIOD, 4))
    mu = log.mean(0)
    sd = np.maximum(log.std(0), 0.15)
    z = (log - mu) / sd
    fz = (lp - mu) / sd
    add(fz.mean(1)[:, None])
    add(fz.std(1)[:, None])
    add(np.mean(z[-36:]))
    add(np.std(z[-36:]))
    result = np.concatenate(cols, axis=-1).astype(np.float32)
    assert result.shape[:2] == (rc.HORIZON, 217) and np.isfinite(result).all()
    return result


def bank(history, origin, family, mode):
    xs, ys, ps, ss, times, source = [], [], [], [], [], []
    for past in rc.ORIGINS:
        if past >= origin:
            break
        n = min(rc.HORIZON, origin - past)
        p = rc.raw_anchor(history[:past], past, mode)[:n]
        x = features(history[:past], past, family, mode)[:n]
        scale = np.sqrt((p + 1) * np.exp(np.log1p(history[:past]).mean(0)))
        ts = np.arange(past, past + n)
        xs.append(x)
        ys.append(history[ts])
        ps.append(p)
        ss.append(scale)
        times.extend(ts)
        source.extend([past] * n)
    times = np.array(times)
    assert times.max() < origin
    count = np.bincount(times, minlength=origin)
    sample = np.broadcast_to((1 / count[times])[:, None], (len(times), 217)).copy()
    return {
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "p": np.concatenate(ps),
        "scale": np.concatenate(ss),
        "weight": sample,
        "times": times,
        "feature_origins": np.array(source),
    }


def decode(d, now, history):
    scale = np.sqrt((now + 1) * np.exp(np.log1p(history).mean(0)))
    delta = np.clip(d * scale, -0.6 * (now + 1), now + 1)
    return np.maximum(now + delta, 0)


def expert_dir(algo, family, origin):
    return ROOT / f"runs/trees/{algo}/{family}/seed{SEED}/{origin}"


def train_one(algo, family, origin, mode):
    out = expert_dir(algo, family, origin)
    if (out / "complete.json").exists():
        return rc.read(out / "complete.json")
    start = time.perf_counter()
    data = rc.Data()
    history = data.values[:origin].copy()
    z = bank(history, origin, family, mode)
    future = features(history, origin, family, mode)
    now = rc.raw_anchor(history, origin, mode)
    x = z["x"].reshape(-1, z["x"].shape[-1])
    y = z["y"].ravel()
    p = z["p"].ravel()
    scale = z["scale"].ravel()
    sw = z["weight"].ravel()
    w, _ = absolute_weights(y, p)
    target = np.clip((y - p) / scale, -6, 6)
    weight = np.clip(w * scale, 0.05, 50) * sw
    cat_idx = [12]
    out.mkdir(parents=True, exist_ok=True)
    feature_hash = hashlib_array(x)
    target_hash = hashlib_array(target)
    weight_hash = hashlib_array(weight)

    if algo == "lightgbm":
        params = dict(
            objective="regression_l1",
            learning_rate=0.02,
            num_leaves=15,
            min_data_in_leaf=1200,
            lambda_l2=200.0,
            max_bin=127,
            feature_fraction=0.9,
            bagging_fraction=0.9,
            bagging_freq=1,
            num_threads=4,
            seed=SEED,
            feature_fraction_seed=SEED,
            bagging_seed=SEED,
            data_random_seed=SEED,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model = lgb.train(
            params,
            lgb.Dataset(x, label=target, weight=weight, categorical_feature=cat_idx),
            num_boost_round=400,
        )
        (out / "model.txt").write_text(model.model_to_string(), encoding="utf8")
        for step in STEPS:
            d = model.predict(future.reshape(-1, future.shape[-1]), num_iteration=step).reshape(
                rc.HORIZON, 217
            )
            np.save(out / f"prediction{step:04d}.npy", decode(d, now, history))
    else:
        import pandas as pd

        model = CatBoostRegressor(
            loss_function="MAE",
            depth=4,
            learning_rate=0.02,
            iterations=400,
            random_seed=SEED,
            l2_leaf_reg=3.0,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        )
        # CatBoost requires categorical columns as int/str, not float ndarray.
        cols = [f"f{i}" for i in range(x.shape[1])]
        x_df = pd.DataFrame(x, columns=cols)
        x_df[cols[12]] = x_df[cols[12]].round().astype(int)
        fut = future.reshape(-1, future.shape[-1])
        fut_df = pd.DataFrame(fut, columns=cols)
        fut_df[cols[12]] = fut_df[cols[12]].round().astype(int)
        train_pool = Pool(x_df, label=target, weight=weight, cat_features=[cols[12]])
        model.fit(train_pool)
        model.save_model(str(out / "model.cbm"))
        for step in STEPS:
            d = model.predict(fut_df, ntree_end=step).reshape(rc.HORIZON, 217)
            np.save(out / f"prediction{step:04d}.npy", decode(d, now, history))

    meta = {
        "origin": origin,
        "seed": SEED,
        "algo": algo,
        "family": family,
        "objective": "scale_l1",
        "anchor_mode": mode,
        "feature_count": int(x.shape[1]),
        "training_examples": int(len(y)),
        "label_min": int(z["times"].min()),
        "label_max": int(z["times"].max()),
        "feature_origins": sorted(set(z["feature_origins"].tolist())),
        "feature_hash_sha256": feature_hash,
        "target_hash_sha256": target_hash,
        "weight_hash_sha256": weight_hash,
        "seconds": time.perf_counter() - start,
        "data": data.fingerprint,
        "predictions": {str(s): rc.sha(out / f"prediction{s:04d}.npy") for s in STEPS},
    }
    rc.write(out / "complete.json", meta)
    print(
        "TRAIN",
        algo,
        family,
        origin,
        "features",
        x.shape[1],
        "seconds",
        round(meta["seconds"], 1),
        flush=True,
    )
    return meta


def hashlib_array(a: np.ndarray) -> str:
    import hashlib

    h = hashlib.sha256()
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def load_expert(algo, family, origin, step=400):
    path = expert_dir(algo, family, origin) / f"prediction{step:04d}.npy"
    meta = rc.read(expert_dir(algo, family, origin) / "complete.json")
    assert rc.sha(path) == meta["predictions"][str(step)]
    return np.load(path, allow_pickle=False)


def evaluate_experts(mode, step=400):
    data = rc.Data()
    rows = []
    for algo in ALGOS:
        for family in FAMILIES:
            folds = []
            for origin in rc.DEV:
                history = data.values[:origin]
                anchor = rc.raw_anchor(history, origin, mode)
                expert = load_expert(algo, family, origin, step)
                y = data.values[origin : origin + rc.HORIZON]
                folds.append(
                    {
                        "origin": origin,
                        **rc.report_vs_reference(y, expert, anchor),
                    }
                )
            agg = rc.aggregate_dev(folds)
            row = {
                "name": f"{algo}_{family}_n{step}",
                "algo": algo,
                "family": family,
                "step": step,
                "anchor_mode": mode,
                **agg,
            }
            rows.append(row)
            print(
                "EVAL",
                row["name"],
                "gain",
                round(row["mean_gain_percent"], 4),
                "wins",
                row["metric_wins"],
                flush=True,
            )
    rc.write(ROOT / "runs/trees/screen_vs_anchor.json", rows)
    return rows


def fuse_onto_G(mode, step=400):
    """Fixed-alpha fusion onto current G when available; else onto anchor."""
    data = rc.Data()
    recipes = []
    for origin in rc.DEV:
        g = rc.load_G(origin)
        base_name = "G" if g is not None else "anchor"
        if g is None:
            g = rc.raw_anchor(data.values[:origin], origin, mode)
        y = data.values[origin : origin + rc.HORIZON]
        # calibration controls
        for factor in rc.CALIBRATIONS:
            pred = rc.calibrate(g, factor)
            recipes.append(
                {
                    "name": f"calibrate_{factor}_{origin}",
                    "kind": "calibration",
                    "origin": origin,
                    "base": base_name,
                    "factor": factor,
                    **rc.report_vs_reference(y, pred, g),
                }
            )
        for algo in ALGOS:
            for family in FAMILIES:
                expert = load_expert(algo, family, origin, step)
                for alpha in rc.ALPHAS:
                    pred = rc.blend(g, expert, alpha)
                    recipes.append(
                        {
                            "name": f"{algo}_{family}_a{alpha}_o{origin}",
                            "kind": "expert_blend",
                            "algo": algo,
                            "family": family,
                            "alpha": alpha,
                            "origin": origin,
                            "base": base_name,
                            **rc.report_vs_reference(y, pred, g),
                        }
                    )
    # Aggregate across DEV for each (algo, family, alpha) and calibrations.
    summary = []
    for algo in ALGOS:
        for family in FAMILIES:
            for alpha in rc.ALPHAS:
                folds = [
                    r
                    for r in recipes
                    if r.get("algo") == algo
                    and r.get("family") == family
                    and r.get("alpha") == alpha
                ]
                # re-shape folds for aggregate_dev
                shaped = [
                    {
                        "origin": f["origin"],
                        "metrics": f["metrics"],
                        "reference_metrics": f["reference_metrics"],
                        "ratios": f["ratios"],
                        "mean_gain_percent": f["mean_gain_percent"],
                        "metric_gain_percent": f["metric_gain_percent"],
                        "improved_metrics": f["improved_metrics"],
                        "mean_ratio": f["mean_ratio"],
                        "worst_ratio": f["worst_ratio"],
                    }
                    for f in folds
                ]
                agg = rc.aggregate_dev(shaped)
                summary.append(
                    {
                        "name": f"{algo}_{family}_alpha{alpha}",
                        "algo": algo,
                        "family": family,
                        "alpha": alpha,
                        "is_catboost_intro": algo == "catboost",
                        **agg,
                    }
                )
    for factor in rc.CALIBRATIONS:
        folds = [r for r in recipes if r.get("kind") == "calibration" and r.get("factor") == factor]
        shaped = [
            {
                "origin": f["origin"],
                "metrics": f["metrics"],
                "reference_metrics": f["reference_metrics"],
                "ratios": f["ratios"],
                "mean_gain_percent": f["mean_gain_percent"],
                "metric_gain_percent": f["metric_gain_percent"],
                "improved_metrics": f["improved_metrics"],
                "mean_ratio": f["mean_ratio"],
                "worst_ratio": f["worst_ratio"],
            }
            for f in folds
        ]
        agg = rc.aggregate_dev(shaped)
        summary.append({"name": f"calibrate_{factor}", "kind": "calibration", "factor": factor, **agg})

    catboost_rows = [r for r in summary if r.get("is_catboost_intro")]
    eligible = [
        r
        for r in catboost_rows
        if r.get("preferred_four_mean") or r.get("preferred_five_mean")
    ]
    lgb_map = {
        (r["family"], r["alpha"]): r
        for r in summary
        if r.get("algo") == "lightgbm"
    }
    better_than_lgb = []
    for r in eligible:
        ctrl = lgb_map.get((r["family"], r["alpha"]))
        if ctrl and r["mean_gain_percent"] > ctrl["mean_gain_percent"]:
            better_than_lgb.append(r)
    g_dev = [o for o in rc.DEV if rc.load_G(o) is not None]
    # Official freeze only when comparing against real G and beating matched LightGBM.
    frozen = None
    audit_best = None
    if better_than_lgb and len(g_dev) == len(rc.DEV):
        frozen = sorted(better_than_lgb, key=lambda r: -r["mean_gain_percent"])[0]
    elif eligible:
        audit_best = sorted(eligible, key=lambda r: -r["mean_gain_percent"])[0]
        reason = []
        if len(g_dev) < len(rc.DEV):
            reason.append("G npy missing on DEV; gains are vs seasonal/CT anchor only")
        if not better_than_lgb:
            reason.append("did not beat matched LightGBM at same family/alpha")
        audit_best = {**audit_best, "note": "; ".join(reason), "upgrade": False}

    # Best LightGBM blend kept as control reference.
    lgb_rows = [r for r in summary if r.get("algo") == "lightgbm"]
    best_lgb = sorted(lgb_rows, key=lambda r: -r["mean_gain_percent"])[0] if lgb_rows else None

    payload = {
        "created_unix": time.time(),
        "anchor_mode": mode,
        "g_available_dev": g_dev,
        "base_note": "Uses temporal G npy when present; otherwise seasonal/CT anchor as provisional base.",
        "fold_recipes": recipes,
        "summary": summary,
        "frozen_candidate": frozen,
        "audit_best_catboost": audit_best,
        "best_lightgbm_control": best_lgb,
        "upgrade_default_csv": False if frozen is None else True,
    }
    rc.write(ROOT / "runs/trees/fuse_dev.json", payload)
    if frozen:
        rc.write(ROOT / "runs/trees/frozen.json", {"selected": [frozen], "source": "fuse_dev", "upgrade": True})
        print("FROZEN", frozen["name"], "gain", round(frozen["mean_gain_percent"], 6), flush=True)
    else:
        if audit_best:
            rc.write(
                ROOT / "runs/trees/audit_candidate.json",
                {"selected": [audit_best], "upgrade": False, "source": "fuse_dev"},
            )
            print("AUDIT_ONLY", audit_best["name"], audit_best.get("note"), flush=True)
        print("NO_CATBOOST_FREEZE", flush=True)
    return payload


def predict_official(algo, family, alpha, step=400):
    mode = rc.anchor_mode()
    data = rc.Data()
    origin = 1728
    history = data.values[:origin]
    g = rc.load_G(origin)
    if g is None:
        g = rc.raw_anchor(history, origin, mode)
    # ensure expert trained
    train_one(algo, family, origin, mode)
    expert = load_expert(algo, family, origin, step)
    pred = rc.blend(g, expert, alpha)
    out = ROOT / f"runs/trees/official/{algo}_{family}_a{alpha}_n{step}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    cols = [f"Cell_{i:03d}" for i in range(1, 218)]
    ts = pd.date_range("2024-12-06 23:00", periods=rc.HORIZON, freq="5min")
    df = pd.DataFrame(pred, columns=cols)
    df.insert(0, "timestamp", ts.strftime("%Y-%m-%d %H:%M:%S"))
    df.to_csv(out, index=False, lineterminator="\n")
    meta = {
        "path": str(out.relative_to(rc.HOME)),
        "sha256": rc.sha(out),
        "algo": algo,
        "family": family,
        "alpha": alpha,
        "anchor_mode": mode,
        "base": "G" if rc.load_G(origin) is not None else "anchor",
    }
    rc.write(out.with_suffix(".json"), meta)
    print("OFFICIAL", meta, flush=True)
    return meta


def register():
    assert not (ROOT / "protocol_trees.json").exists()
    mode = rc.anchor_mode()
    rc.write(
        ROOT / "protocol_trees.json",
        {
            "created_unix": time.time(),
            "track": "catboost_vs_lightgbm",
            "families": FAMILIES,
            "algorithms": ALGOS,
            "objective": "scale_l1",
            "steps": STEPS,
            "dev": rc.DEV,
            "confirm": rc.CONFIRM,
            "alphas": rc.ALPHAS,
            "calibrations": rc.CALIBRATIONS,
            "anchor_mode_at_register": mode,
            "status": rc.status_snapshot(),
            "design": "2 families × 2 algos × 3 DEV = 12 fits; fuse with alpha 0.05/0.10/0.20 onto G; max 1 CatBoost freeze.",
            "sources": [
                {"url": "https://catboost.ai/", "use": "Ordered boosting residual control vs LightGBM."},
                {"url": "https://lightgbm.readthedocs.io/", "use": "Matched medium capacity residual tree control."},
            ],
        },
    )
    print("REGISTERED trees protocol; anchor_mode=", mode, flush=True)


def train_matrix():
    mode = rc.anchor_mode()
    assert (ROOT / "protocol_trees.json").exists()
    for algo in ALGOS:
        for family in FAMILIES:
            for origin in rc.DEV:
                train_one(algo, family, origin, mode)
    evaluate_experts(mode)
    fuse_onto_G(mode)


def confirm_frozen():
    frozen_path = ROOT / "runs/trees/frozen.json"
    assert frozen_path.exists(), "No frozen CatBoost candidate"
    frozen = rc.read(frozen_path)["selected"][0]
    mode = rc.anchor_mode()
    data = rc.Data()
    algo, family, alpha = frozen["algo"], frozen["family"], frozen["alpha"]
    folds = []
    for origin in rc.CONFIRM:
        train_one(algo, family, origin, mode)
        g = rc.load_G(origin)
        if g is None:
            g = rc.raw_anchor(data.values[:origin], origin, mode)
        expert = load_expert(algo, family, origin, 400)
        pred = rc.blend(g, expert, alpha)
        y = data.values[origin : origin + rc.HORIZON]
        folds.append({"origin": origin, **rc.report_vs_reference(y, pred, g)})
    # six-window with DEV from fuse file
    fuse = rc.read(ROOT / "runs/trees/fuse_dev.json")
    dev_folds = [
        f
        for f in fuse["summary"]
        if f.get("name") == frozen["name"]
    ]
    payload = {
        "frozen": frozen,
        "confirmation": rc.aggregate_dev(folds),
        "dev_summary": dev_folds[0] if dev_folds else None,
    }
    rc.write(ROOT / "runs/trees/confirmation.json", payload)
    print("CONFIRM", payload["confirmation"]["mean_gain_percent"], flush=True)
    predict_official(algo, family, alpha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["register", "train", "fuse", "confirm", "status", "official"],
    )
    parser.add_argument("--algo", default="catboost")
    parser.add_argument("--family", default="dynamic")
    parser.add_argument("--alpha", type=float, default=0.1)
    args = parser.parse_args()
    if args.command == "register":
        register()
    elif args.command == "train":
        train_matrix()
    elif args.command == "fuse":
        fuse_onto_G(rc.anchor_mode())
    elif args.command == "confirm":
        confirm_frozen()
    elif args.command == "status":
        print(rc.status_snapshot())
    elif args.command == "official":
        predict_official(args.algo, args.family, args.alpha)
