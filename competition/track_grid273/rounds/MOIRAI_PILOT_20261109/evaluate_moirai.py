"""Score Moirai medians and fixed high-flow blends on the existing windows."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
MASKS = {"grid273": (10_000, 100_000), "cell30": (300_000, 1_000_000)}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score(truth, prediction, thresholds):
    error = np.abs(truth - prediction)
    masks = (truth > 0, *(truth >= threshold for threshold in thresholds))
    names = ("MAE", "RMSE", "MAPE", *(f"MAPE_ge_{threshold}" for threshold in thresholds))
    values = [error.mean(), np.sqrt(np.mean(error ** 2))]
    values.extend(np.mean(100 * error[mask] / truth[mask]) for mask in masks)
    return dict(zip(names, map(float, values)))


def score_panel(truth, baseline, variants, thresholds):
    low, high = np.log10(thresholds)
    weight = 0.5 * np.clip((np.log10(np.maximum(baseline, 1)) - low) / (high - low), 0, 1)
    scores = {"baseline": score(truth, baseline, thresholds)}
    for name, forecast in variants.items():
        scores[name] = score(truth, forecast, thresholds)
        scores[f"blend_{name}"] = score(truth, baseline + weight * (forecast - baseline), thresholds)
    return scores


def main():
    plan = json.loads((ROOT / "PLAN.json").read_text())
    audit = json.loads((ROOT / "GPU_AUDIT.json").read_text())
    assert digest(ROOT / "validation_inputs.npz") == plan["input_sha256"]
    assert digest(ROOT / "MOIRAI_QUANTILES.npz") == audit["predictions_sha256"]
    median = audit["quantiles"].index(0.5)
    result = dict(plan=plan, audit=audit, tracks={})
    with np.load(ROOT / "validation_inputs.npz", allow_pickle=False) as panel, np.load(ROOT / "MOIRAI_QUANTILES.npz", allow_pickle=False) as prediction:
        for track, thresholds in MASKS.items():
            windows = {}
            series = panel[f"{track}_values"]
            pool = {name: [] for name in ("truth", "baseline", *plan["variants"])}
            for origin in plan["origins"]:
                truth = series[origin:origin + plan["horizon"]]
                baseline = panel[f"{track}_baseline_{origin}"]
                variants = {name: prediction[f"{track}_{origin}_{name}"][:, median, :].T for name in plan["variants"]}
                assert all(y.shape == truth.shape and np.isfinite(y).all() for y in (baseline, *variants.values()))
                windows[str(origin)] = score_panel(truth, baseline, variants, thresholds)
                for name, array in dict(truth=truth, baseline=baseline, **variants).items():
                    pool[name].append(array)
                if track == "grid273" and origin == 1439:
                    subset = panel["grid_pilot_indices"]
                    windows["timegpt_matched_24"] = score_panel(truth[:, subset], baseline[:, subset],
                        {name: y[:, subset] for name, y in variants.items()}, thresholds)
            pooled = {name: np.concatenate(arrays) for name, arrays in pool.items()}
            truth, baseline = pooled.pop("truth"), pooled.pop("baseline")
            result["tracks"][track] = dict(windows=windows, pooled=score_panel(truth, baseline, pooled, thresholds))
    (ROOT / "MOIRAI_RESULTS.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for track, rows in result["tracks"].items():
        for window in ("pooled", "matched_timegpt"):
            metrics = rows["pooled"] if window == "pooled" else rows["windows"]["timegpt_matched_24" if track == "grid273" else "1439"]
            print(track, window)
            for name, row in metrics.items():
                print(name, [round(x, 4) for x in row.values()])


if __name__ == "__main__":
    main()
