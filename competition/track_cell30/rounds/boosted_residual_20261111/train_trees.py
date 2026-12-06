"""Train protected pooled boosted-tree residual heads without development access."""

import hashlib
import json
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"second_guarded_residual_20261111"
SHARED = HERE.parent/"weekend_transfer_20261111"
HEADS = ("MAE", "RMSE", "MAPE", "MAPE_ge_300000", "MAPE_ge_1000000")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def train(origin, output):
    input_path = PRIOR/"teacher_inputs"/f"{origin}.npz"
    info = json.loads(input_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert info["prepared_sha256"] == sha(input_path)
    assert info["source_sha256"] == sha(SHARED/"prepare.py")
    assert info["global_protocol_wrapper_sha256"] == sha(PRIOR/"prepare_teacher.py")
    assert info["all_protected_blocks_globally_excluded"] and all(v["visible_sunday"] == 24 for v in info["domains"].values())
    # Select explicit keys. In particular, no *_future_y is read.
    with np.load(input_path, allow_pickle=False) as data:
        x = np.concatenate([data[f"{d}_train_x"] for d in ("cell30", "aux187")])
        y = np.concatenate([data[f"{d}_train_y"] for d in ("cell30", "aux187")]).astype(float)
        ref = np.concatenate([data[f"{d}_train_ref"] for d in ("cell30", "aux187")]).astype(float)
        weights = np.concatenate([data[f"{d}_train_weight"] for d in ("cell30", "aux187")]).astype(float)
        future_x = data["cell30_future_x"].copy()
        future_ref = data["cell30_future_ref"].astype(float)
    scale = np.maximum(np.expm1(15*x[:, 1].astype(float)), 1.)
    future_scale = np.maximum(np.expm1(15*future_x[..., 1].astype(float)), 1.)
    target = (y-ref)/scale
    for seed in (1903, 42):
        forecasts = []
        for h, head in enumerate(HEADS):
            if h == 1:
                active = np.ones(len(y), bool)
                w = weights*scale**2
            elif h == 0:
                active = np.ones(len(y), bool)
                w = weights*scale
            else:
                threshold = (0., 3e5, 1e6)[h-2]
                active = y > 0 if h == 2 else y >= threshold
                w = weights*scale/np.maximum(y, 1.)
            w = w[active]
            w = w/w.mean()
            dataset = lgb.Dataset(x[active], label=target[active], weight=w, free_raw_data=True)
            params = {"objective": "regression" if h == 1 else "regression_l1", "verbosity": -1,
                      "num_leaves": 15, "max_depth": 4, "min_data_in_leaf": 256,
                      "learning_rate": .03, "lambda_l2": 20., "max_bin": 63,
                      "feature_fraction": .9, "bagging_fraction": .85, "bagging_freq": 1,
                      "seed": seed, "bagging_seed": seed, "feature_fraction_seed": seed,
                      "num_threads": 6, "deterministic": True, "force_col_wise": True}
            model = lgb.train(params, dataset, num_boost_round=180)
            relative = model.predict(future_x.reshape(-1, future_x.shape[-1])).reshape(future_ref.shape)
            prediction = np.maximum(future_ref+future_scale*relative, 0.)
            assert prediction.shape == (289, 30) and np.isfinite(prediction).all()
            forecasts.append(prediction)
            (output/f"{origin}_s{seed}_{h}.txt").write_text(model.model_to_string(), encoding="utf-8")
        path = output/f"{origin}_s{seed}.npz"
        np.savez_compressed(path, cell30=np.stack(forecasts))
        write(path.with_suffix(".json"), {"input_sha256": sha(input_path), "forecast_sha256": sha(path),
              "script_sha256": sha(Path(__file__)), "plan_sha256": sha(HERE/"PLAN.json"),
              "seed": seed, "trees": 180, "heads": HEADS, "sunday_dev_or_reserve_used": False})
        print(origin, seed, "finished", flush=True)


def main():
    output = HERE/"trained"
    output.mkdir(exist_ok=True)
    if any(output.glob("*.npz")):
        raise FileExistsError("Existing frozen forecasts; use a fresh output copy")
    write(output/"environment.json", {"lightgbm": lgb.__version__, "numpy": np.__version__,
          "python": platform.python_version(), "script_sha256": sha(Path(__file__)), "threads": 6})
    start = time.perf_counter()
    for origin in (861, 1150, 1439, 1728):
        train(origin, output)
    print("COMPLETE", round(time.perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    main()
