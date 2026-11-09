"""Train causal MAE and RMSE specialists on cached Grid273 forecasts."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
NIGHT = HERE.parent / "night_peak_r70_20261109"
sys.path.insert(0, str(NIGHT))
from walkforward import FOLDS, R70, read_inputs, source_forecasts, train_clock_profile
from tune import load_quantile


FWD = (336, 625, 861, 1150, 1439, 1728)
WEEK = (576, 865, 1440)
HORIZON = 289
MODELS = {
    "ch": ("chronos", "raw"), "chl": ("chronos", "log"),
    "tf": ("timesfm", "asinh"), "tfr": ("timesfm", "raw"),
    "ts": ("timestral", "raw"), "tg": ("t0gamma", "asinh"),
    "tb": ("t0beta", "asinh"), "toto": ("toto1b", "asinh_joint"),
    "totor": ("toto1b", "raw_joint"), "totol": ("toto1b", "log_joint"),
    "small": ("toto22m", "asinh_joint"),
}
SEED = 1903


@dataclass
class Snapshot:
    key: tuple
    index: pd.DatetimeIndex
    anchor: np.ndarray
    truth: np.ndarray | None
    features: np.ndarray
    scale: np.ndarray
    bank: dict


def past(frame, cutoff):
    return frame.loc[pd.to_datetime(frame.index) < cutoff]


def snapshot(tag, origin, full, template, weekday, sunday):
    if tag == "fwd":
        target = template if origin == 1728 else full.iloc[origin:origin + HORIZON]
        history = weekday if origin == 1728 else past(weekday, pd.Timestamp(target.index[0]))
    elif origin == 1440:
        target, history = sunday, weekday
    else:
        target, history = weekday.iloc[origin:origin + HORIZON], weekday.iloc[:origin]
    index = pd.to_datetime(target.index)
    n = len(target)
    truth = None if origin == 1728 else target.to_numpy(float)
    anchor, peak = (x[:n] for x in source_forecasts(tag, origin))
    family_q = {
        name: load_quantile(tag, origin, family, representation, (.1, .5, .8, .9))[:, :n]
        for name, (family, representation) in MODELS.items()
    }
    mean, median, high, _, _, _, _ = train_clock_profile(history, index, anchor)
    family_median = np.stack([q[1] for q in family_q.values()])
    consensus = np.median(family_median, axis=0)
    upper = np.median(np.stack([q[2] for q in family_q.values()]), axis=0)
    width = np.median(np.stack([q[3] - q[0] for q in family_q.values()]), axis=0)
    scale = np.maximum(.65 * anchor + .35 * mean, 1e5)
    latest = history.to_numpy(float)[-min(96, len(history)):]
    recent = np.broadcast_to(latest.mean(axis=0), anchor.shape)
    last_day = history.to_numpy(float)[-min(288, len(history)):]
    level = np.broadcast_to(np.maximum(last_day.mean(axis=0), 1e4), anchor.shape)
    clock = (index.hour.to_numpy() * 60 + index.minute.to_numpy()) / 1440.
    features = [
        np.log1p(anchor), np.log1p(scale), np.log1p(level),
        np.log1p(recent) - np.log1p(level), mean / scale, median / scale, high / scale,
        consensus / scale, upper / scale, width / scale, (peak - anchor) / scale,
        *(np.broadcast_to(clock_value[:, None], anchor.shape) for clock_value in (
            np.sin(2 * np.pi * clock), np.cos(2 * np.pi * clock), clock,
            np.arange(n) / 288.,
        )),
        *(q[1] / scale for q in family_q.values()),
        *((q[3] - q[1]) / scale for q in family_q.values()),
    ]
    bank = {
        "peak": peak,
        "clock_mean": mean, "clock_median": median, "clock_75": high,
        "consensus": consensus, "consensus_upper": .58 * consensus + .42 * upper,
        **{name: q[1].astype(float) for name, q in family_q.items()},
        "toto_tail": .55 * family_q["toto"][1] + .45 * family_q["toto"][2],
        "times_tail": .55 * family_q["tf"][1] + .45 * family_q["tf"][2],
    }
    return Snapshot((tag, origin), index, anchor, truth, np.stack(features, axis=-1).astype(np.float32),
                    scale, bank)


def training_rows(current, snapshots):
    """One training row per historical timestamp and grid, after the forecast."""
    tag, origin = current.key
    prior = [item for key, item in snapshots.items() if key[0] == tag and key[1] < origin]
    pieces = []
    for i, s in enumerate(prior):
        # Sunday is deliberately treated as a weekday-only transfer check.
        end = len(s.index) if tag == "wk" and origin == 1440 else int(
            s.index.searchsorted(current.index[0]))
        if i + 1 < len(prior):
            end = min(end, int(s.index.searchsorted(prior[i + 1].index[0])))
        if not end:
            continue
        # The earliest R70 forecast can have a long lead, but remains causal.
        eligible = s.anchor[:end] >= 1.2e5
        pieces.append((s.features[:end][eligible], s.truth[:end][eligible] / s.scale[:end][eligible],
                       s.scale[:end][eligible], str(s.index[end - 1])))
    if not pieces:
        return None
    x, y, scale = [np.concatenate(values) for values in list(zip(*pieces))[:3]]
    return x, y, scale, [item[-1] for item in pieces]


def fit_heads(snapshots, model_dir=None):
    audit = {}
    for key, s in snapshots.items():
        rows = training_rows(s, snapshots)
        if rows is None:
            s.bank.update({"median_head": s.anchor, "mean_head": s.anchor})
            audit[str(key)] = {"rows": 0}
            continue
        x, y, scale, maxima = rows
        settings = dict(learning_rate=.045, num_leaves=18, max_depth=5, min_data_in_leaf=160,
                        lambda_l2=8., num_threads=4, verbosity=-1, seed=SEED,
                        deterministic=True, force_col_wise=True)
        for name, objective, power in (("median_head", "regression_l1", 1.),
                                       ("mean_head", "regression", 1.65)):
            weight = np.minimum(scale / 1e6, 8.) ** power
            dataset = lgb.Dataset(x, label=np.clip(y, 0., 5.), weight=weight)
            model = lgb.train(dict(settings, objective=objective), dataset, num_boost_round=85)
            pred = model.predict(s.features.reshape(-1, x.shape[1]), num_threads=4).reshape(s.anchor.shape)
            s.bank[name] = np.clip(pred * s.scale, .32 * s.anchor, 1.95 * s.anchor)
            if model_dir is not None:
                model.save_model(str(model_dir / f"{key[0]}_{key[1]}_{name}.txt"))
        audit[str(key)] = {"rows": len(y), "max_label_by_source": maxima, "seed": SEED}
        print(key, "trained", len(y), "high/middle-flow samples", flush=True)
    return audit


def build_snapshots(full, template, weekday, sunday):
    return {(tag, origin): snapshot(tag, origin, full, template, weekday, sunday)
            for tag, origins in (("fwd", FWD), ("wk", WEEK)) for origin in origins}


def main():
    output = HERE / "results"
    output.mkdir(parents=True, exist_ok=True)
    full, template, weekday, sunday = read_inputs()
    snapshots = build_snapshots(full, template, weekday, sunday)
    audit = fit_heads(snapshots)
    np.savez_compressed(output / "heads.npz", **{
        f"{tag}_{origin}_{name}": array
        for (tag, origin), s in snapshots.items()
        for name, array in s.bank.items() if name in ("median_head", "mean_head")
    })
    (output / "training.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
