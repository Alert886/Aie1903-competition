"""Causal foundation-conditioned risk teachers without residual clipping."""

import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SHARED = HERE.parent/"boosted_residual_20261111"
sys.path.insert(0, str(SHARED))
import fixed_legacy

core = fixed_legacy.core
BANK = HERE.parent/"eight_phase_sealed_20261109/inputs/weekday_bank.npz"
WEEKDAY = core.ROOT/"round41_cell30_sunday_holdout_20261103/weekday_train.csv"
FAMILIES = ("chronos_raw", "chronos_log", "times_raw", "times_asinh", "toto_raw", "toto_asinh", "toto_log")
CANONICAL = (288, 576, 864, 1152)
TARGETS = (571, 860, 1149, 1438)
HEADS = core.METRICS
spec = importlib.util.spec_from_file_location("causal_clock", core.ROOT/"track_grid273/rounds/eight_phase_sealed_20261109/segment_experiment.py")
clock = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = clock
spec.loader.exec_module(clock)


def snapshot(bank, prefix, origin):
    history = np.asarray(prefix[:origin], float)
    assert len(history) == origin
    q = np.maximum(np.stack([bank[f"{origin}_{f}"] for f in FAMILIES]).astype(float), 0.)
    assert q.shape == (7, 9, 289, 30) and np.isfinite(q).all()
    scale = np.maximum(history.mean(axis=0), 2e4)
    reference = np.maximum(np.median(q[:, 4], axis=0), 1.)
    mean, median, micro, tiny, p1, p2, mask1, mask2 = clock.same_clock(history, origin, 289, clock.CELL30)
    minutes = ((origin+np.arange(289)) % 288)*5
    phi = 2*np.pi*minutes[:, None]/1440.
    expand = lambda z: np.broadcast_to(z, reference.shape)
    quantile_features = (q/scale).reshape(63, 289, 30).transpose(1, 2, 0)
    fields = [expand(np.log1p(scale)), np.log1p(reference), mean/scale, median/scale,
              micro/scale, tiny, p1, p2, mask1/scale, mask2/scale,
              expand(history.std(axis=0)/scale), expand(np.log1p(history[-288:].mean(axis=0))-np.log1p(scale)),
              *[expand(fn(k*phi)) for k in (1, 2, 3) for fn in (np.sin, np.cos)]]
    x = np.concatenate((quantile_features, np.stack(fields, axis=-1)), axis=-1).astype(np.float32)
    return x, reference, np.broadcast_to(scale, reference.shape).copy()


def prepare(origin):
    prefix_frame = pd.read_csv(WEEKDAY, index_col=0, nrows=origin)
    dates = pd.to_datetime(prefix_frame.index)
    assert len(prefix_frame) == origin and not (dates.dayofweek >= 5).any()
    prefix = prefix_frame.to_numpy(float)
    pieces = []
    with np.load(BANK, allow_pickle=False) as bank:
        for past in CANONICAL:
            if past >= origin:
                continue
            n = min(288, origin-past)
            x, ref, scale = snapshot(bank, prefix, past)
            y = prefix[past:past+n]
            pieces.append((x[:n].reshape(-1, x.shape[-1]), ref[:n].ravel(), scale[:n].ravel(), y.ravel()))
        future_x, future_ref, future_scale = snapshot(bank, prefix, origin)
    x, ref, scale, y = [np.concatenate(parts) for parts in zip(*pieces)]
    assert len(y) == (origin-288)*30 and np.isfinite(x).all() and np.isfinite(y).all()
    return {"train_x": x, "train_ref": ref, "train_scale": scale, "train_y": y,
            "future_x": future_x, "future_ref": future_ref, "future_scale": future_scale}


def train(origin, output):
    data = prepare(origin)
    x, ref, scale, y = [data[f"train_{key}"] for key in ("x", "ref", "scale", "y")]
    target = (y-ref)/scale
    original = origin+290
    for seed in (1903, 42):
        predictions = []
        for h in range(5):
            if h <= 1:
                active = np.ones(len(y), bool)
                weight = scale**(2 if h == 1 else 1)
            else:
                threshold = (0., 3e5, 1e6)[h-2]
                active = y > 0 if h == 2 else y >= threshold
                weight = scale/np.maximum(y, 1.)
            w = weight[active]
            w = w/w.mean()
            dataset = lgb.Dataset(x[active], label=target[active], weight=w)
            model = lgb.train({"objective": "regression" if h == 1 else "regression_l1",
                 "num_leaves": 7, "max_depth": 3, "min_data_in_leaf": 200, "learning_rate": .04,
                 "lambda_l2": 20., "max_bin": 63, "feature_fraction": .9, "bagging_fraction": .85,
                 "bagging_freq": 1, "seed": seed, "feature_fraction_seed": seed, "bagging_seed": seed,
                 "deterministic": True, "force_col_wise": True, "num_threads": 6, "verbosity": -1},
                 dataset, num_boost_round=90)
            xf = data["future_x"]
            raw = model.predict(xf.reshape(-1, xf.shape[-1])).reshape(data["future_ref"].shape)
            p = np.maximum(data["future_ref"]+data["future_scale"]*raw, 0.)
            assert p.shape == (289, 30) and np.isfinite(p).all()
            predictions.append(p)
            (output/f"{original}_s{seed}_{h}.txt").write_text(model.model_to_string(), encoding="utf-8")
        path = output/f"{original}_s{seed}.npz"
        np.savez_compressed(path, cell30=np.stack(predictions))
        core.write(path.with_suffix(".json"), {"origin_weekday": origin, "origin_original": original,
             "max_training_label_weekday": origin-1, "train_rows": len(y), "trees": 90, "seed": seed,
             "heads": HEADS, "forecast_sha256": core.sha(path), "script_sha256": core.sha(Path(__file__)),
             "plan_sha256": core.sha(HERE/"PLAN.json"), "weekday_sha256": core.sha(WEEKDAY),
             "bank_sha256": core.sha(BANK), "sunday_used": False})
        print(original, seed, len(y), "finished", flush=True)


def main():
    meta = core.read(BANK.with_suffix(".json"))
    assert meta["weekday_file_sha256"] == core.sha(WEEKDAY) == clock.CELL30.weekday_sha
    assert meta["bank_sha256"] == core.sha(BANK)
    assert meta["quantile_levels"] == [i/10 for i in range(1, 10)]
    for o in set(CANONICAL)|set(TARGETS):
        assert meta["origins"][str(o)]["forecast_start"] == str(pd.Timestamp("2024-12-02")+pd.Timedelta(minutes=5*o))
    output = HERE/"trained"
    output.mkdir(exist_ok=False)
    core.write(output/"environment.json", {"python": platform.python_version(), "lightgbm": lgb.__version__,
         "numpy": np.__version__, "pandas": pd.__version__, "script_sha256": core.sha(Path(__file__)),
         "clock_source_sha256": core.sha(Path(clock.__file__)), "threads": 6})
    start = time.perf_counter()
    for origin in TARGETS:
        train(origin, output)
    print("COMPLETE", round(time.perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    main()
