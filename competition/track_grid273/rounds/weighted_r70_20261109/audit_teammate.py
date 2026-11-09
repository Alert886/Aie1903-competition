"""Replay the teammate's original forward predictions and ablate their stages on CUDA."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch


METRICS = ("MAE", "RMSE", "MAPE", "MAPE_ge_10000", "MAPE_ge_100000")
WEIGHTS = np.array([.30, .30, .10, .15, .15])
ORIGINS = (861, 1150, 1439, 1728)
HORIZON = 289


def score(y, p):
    error = (y - p).abs()
    return torch.stack([
        error.mean(), error.square().mean().sqrt(),
        *(100 * (error[mask] / y[mask]).mean() for mask in (y > 0, y >= 1e4, y >= 1e5)),
    ]).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--budget", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, budget = args.original, args.budget
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(source / "input"))
    import fuse_r8_v5 as fusion
    import r70_guarded_recombination as guarded

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    gpu = torch.device("cuda")
    train = pd.read_csv(source / "input/data/grid_train.csv").iloc[:, 1:].to_numpy(float)
    r70_formal = pd.read_csv(source / "input/r70.csv").iloc[:, 1:].to_numpy(float)
    selected = json.loads((budget / "r8_v5_budget_fusion/selection.json").read_text())["selected"]
    config = SimpleNamespace(experts=source / "experts", calibration=source / "learned_calibration")
    recipe = json.loads((source / "guarded_recombination/frozen_selection.json").read_text())["chosen"]["recipe"]
    all_scores, predictions = {}, {}
    for origin in ORIGINS:
        anchor = np.load(source / f"rebuilt/predictions/{origin}/grand_pareto_5m.npy")
        if origin == 1728:
            np.testing.assert_allclose(anchor, r70_formal, atol=1e-7, rtol=0)
            anchor = r70_formal
        variants = {"R70": anchor}
        if origin in (861, 1150):
            low, high = guarded.load_branches(config, origin, anchor)
            variants["GPU1"] = guarded.proposal(anchor, low, high, recipe)
        else:
            variants["GPU1"] = np.load(source / f"guarded_recombination/{origin}/prediction.npy")
        for index in (2, 3, 4, 5):
            variants[f"V{index}"] = np.load(source / f"v{index}_reference_windows_20261107/prediction_{origin}.npy")
        members = np.load(budget / f"r8_budget_aligned/members_{origin}.npy")
        variants["R8"] = np.load(budget / f"r8_budget_aligned/prediction_{origin}.npy")
        pool = fusion.options(members, variants["V5"])
        directions = fusion.directions(variants["V5"], variants["V5"], pool)
        adjustment = (fusion.DAMPING * directions @ selected["weights"]).reshape(anchor.shape)
        variants["V12"] = np.maximum(variants["V5"] + adjustment, 0.)
        if origin in (1439, 1728):
            recorded = np.load(budget / f"r8_v5_budget_fusion/{selected['profile']}_prediction_{origin}.npy")
            np.testing.assert_allclose(variants["V12"], recorded, atol=1e-7, rtol=0)
        for name, prediction in variants.items():
            predictions[f"{origin}_{name}"] = prediction
        if origin == 1728:
            continue
        # Hold the previous stage fixed outside each flow band.
        tests = dict(variants)
        tests.update({
            "GPU1_low_only": np.where(anchor < 1e4, variants["GPU1"], anchor),
            "GPU1_peak_only": np.where(anchor > 2e6, variants["GPU1"], anchor),
            "V2_without_GPU1_peak": np.where(anchor > 2e6, anchor, variants["V2"]),
            "V5_under_10k_only": np.where(anchor < 1e4, variants["V5"], variants["V4"]),
            "V12_under_10k_only": np.where(anchor < 1e4, variants["V12"], variants["V5"]),
        })
        target = torch.as_tensor(train[origin:origin + HORIZON], device=gpu)
        base = score(target, torch.as_tensor(anchor, device=gpu))
        rows = {}
        for name, prediction in tests.items():
            observed = score(target, torch.as_tensor(prediction, device=gpu))
            gains = 100 * (1 - observed / base)
            rows[name] = {
                "metrics": dict(zip(METRICS, observed)),
                "gains_vs_R70_pct": dict(zip(METRICS, gains)),
                "weighted_gain_pct": float(WEIGHTS @ gains),
            }
        all_scores[str(origin)] = rows
    np.savez_compressed(args.output / "teammate_aligned.npz", **predictions)
    (args.output / "teammate_ablation.json").write_text(json.dumps({
        "device": torch.cuda.get_device_name(), "torch": torch.__version__,
        "weights": dict(zip(METRICS, WEIGHTS)), "windows": all_scores,
    }, indent=2), encoding="utf-8")
    print("Audited", sorted(all_scores), "on", torch.cuda.get_device_name(), flush=True)


if __name__ == "__main__":
    main()
