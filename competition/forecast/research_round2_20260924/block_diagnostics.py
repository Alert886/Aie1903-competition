"""Conditional within-day uncertainty, preserving all simultaneous cells together.

Circular moving-block bootstrap is descriptive here, NOT a future-day guarantee,
and does not alter the predeclared gate or perform any model selection.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import load_cell217


def sufficient(y, p):
    e = np.abs(p - y)
    parts = [e.mean(1), (e ** 2).mean(1), (e / y).mean(1)]
    for threshold in [3e5, 1e6]:
        mask = y >= threshold
        parts += [(e / y * mask).sum(1), mask.sum(1)]
    return np.stack(parts, axis=1)


def evaluate(stats, indices):
    s = stats[indices].mean(axis=1)
    return np.stack([s[:, 0], np.sqrt(s[:, 1]), s[:, 2], s[:, 3] / s[:, 4], s[:, 5] / s[:, 6]], axis=1)


def main():
    _, _, _, y = load_cell217(HERE.parent / "data")
    results = json.loads((HERE / "retrieval_results.json").read_text())
    rng = np.random.default_rng(20260924)
    records = []
    with np.load(HERE / "retrieval_predictions.npz", allow_pickle=False) as pack:
        for row in results["rows"]:
            role, origin = row["role"], row["origin"]
            if role == "tune":
                continue
            truth = y[origin:origin + 289]
            b, c = sufficient(truth, pack[f"{role}__baseline"]), sufficient(truth, pack[f"{role}__candidate"])
            for block in [12, 36]:
                starts = rng.integers(0, 289, size=(2000, int(np.ceil(289 / block))))
                ix = ((starts[..., None] + np.arange(block)) % 289).reshape(2000, -1)[:, :289]
                relative = (evaluate(c, ix) / evaluate(b, ix)).mean(axis=1)
                records.append({"role": role, "block_steps": block, "resamples": 2000,
                                "relative_mean_interval_95": np.quantile(relative, [.025, .975]).tolist(),
                                "fraction_below_one": float(np.mean(relative < 1))})
    report = {"seed": 20260924, "records": records,
              "interpretation": "Conditional stability within each observed day. All 217 cells share each sampled time block. Not a significance claim across future days; only 6 daily cycles and prior exploration remain limitations."}
    (HERE / "block_diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(records))


if __name__ == "__main__":
    main()
