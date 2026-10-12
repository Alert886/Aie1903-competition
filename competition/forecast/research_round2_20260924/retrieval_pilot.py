"""Causal, phase-local retrieval correction. A project prototype, not a paper reproduction."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from common import METRICS, accept_candidate, history_cube, load_cell217, reduce_cube, relative_mean, score_flat


def forecast(history, config):
    # Only a truncated history is accepted. No future-label array enters this API.
    history = np.asarray(history, dtype=np.float64)
    origin, n = history.shape
    horizon, lookback = config["horizon"], config["lookback"]
    baseline = reduce_cube(history_cube(history, np.arange(origin, origin + horizon), origin), "gmean")
    candidates = np.arange(lookback, origin - horizon + 1)
    phase = ((candidates - origin + 144) % 288) - 144
    keep = abs(phase) <= config["clock_radius_steps"]
    candidates, phase = candidates[keep], phase[keep]
    if not len(candidates):
        return baseline, baseline.copy(), {"donor_windows": 0, "reason": "insufficient fully observed analogues"}
    log_y = np.log(np.maximum(history, 1.0))
    coarse = config["coarsening"]
    query = log_y[-lookback:].T
    q_center = np.median(query, axis=1)
    q_features = (query - q_center[:, None]).reshape(n, -1, coarse).mean(axis=-1)
    contexts = np.stack([log_y[p - lookback:p].T for p in candidates])
    centers = np.median(contexts, axis=-1)
    features = ((contexts - centers[..., None]).reshape(-1, lookback // coarse, coarse).mean(axis=-1))
    d = (np.sum(q_features ** 2, axis=1)[:, None] + np.sum(features ** 2, axis=1)[None, :] - 2 * q_features @ features.T) / q_features.shape[1]
    d = np.maximum(d, 0) + 0.05 * np.repeat((phase / config["clock_radius_steps"]) ** 2, n)[None, :]
    output = baseline.copy()
    neighbour_distances, donor_cells, selected_origins = [], [], []
    for cell in range(n):
        # Multiple near-identical windows of one donor do not count as independent neighbours.
        by_cell = d[cell].reshape(len(candidates), n)
        best_window = np.argmin(by_cell, axis=0)
        per_donor_distance = by_cell[best_window, np.arange(n)]
        donors = np.argsort(per_donor_distance, kind="stable")[:config["neighbours"]]
        distance = per_donor_distance[donors]
        weights = np.exp(-(distance - distance.min()) / config["temperature"])
        weights /= weights.sum()
        log_futures = []
        for donor in donors:
            wi = best_window[donor]
            start = candidates[wi]
            assert start + horizon <= origin
            log_futures.append(log_y[start:start + horizon, donor] - centers[wi, donor] + q_center[cell])
            selected_origins.append(int(start))
        retrieved_log = weights @ np.stack(log_futures)
        alpha = config["max_correction_weight"] * np.exp(-float(weights @ distance))
        correction = np.clip(retrieved_log - np.log(baseline[:, cell]), -config["log_ratio_clip"], config["log_ratio_clip"])
        output[:, cell] = baseline[:, cell] * np.exp(alpha * correction)
        neighbour_distances.append(float(weights @ distance))
        donor_cells.append([int(x) for x in donors])
    assert output.shape == (horizon, n) and np.isfinite(output).all()
    return baseline, output, {"donor_windows": int(len(candidates)), "donor_series": n,
                            "eligible_origin_min": int(candidates.min()), "eligible_origin_max": int(candidates.max()),
                            "latest_donor_label": max(selected_origins) + horizon - 1,
                            "current_origin": origin, "mean_selected_distance": float(np.mean(neighbour_distances)),
                            "neighbour_cells": donor_cells}


def main():
    plan_path = HERE / "retrieval_plan.json"
    config = json.loads(plan_path.read_text(encoding="utf-8"))
    assert config["candidate_count"] == 1
    _, _, _, values = load_cell217(ROOT / "data")
    started = time.perf_counter()
    rows, diagnostics, arrays = [], {}, {}
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    result = {"plan_sha256": plan_sha, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
              "baseline": "aligned seasonal geometric mean", "candidate": config["experiment_id"], "rows": rows,
              "adopted": False, "scope": config["scope"]}
    for role in ["tune", "confirm", "audit"]:
        origin = config[f"{role}_origin_index"]
        baseline, pred, info = forecast(values[:origin].copy(), config)
        truth = values[origin:origin + config["horizon"]]
        base_score, score = score_flat(truth, baseline), score_flat(truth, pred)
        passed = bool(accept_candidate(score, base_score))
        rows.append({"role": role, "origin": origin, "baseline": base_score, "candidate": score,
                     "relative_mean": relative_mean(score, base_score), "wins": sum(score[m] < base_score[m] for m in METRICS),
                     "passes_gate": passed})
        diagnostics[role] = info
        arrays[f"{role}__baseline"], arrays[f"{role}__candidate"] = baseline, pred
        if role == "tune":
            frozen = {"candidate": result["candidate"], "plan_sha256": plan_sha,
                      "script_sha256": result["script_sha256"], "tune_passed": passed,
                      "confirmation_candidate_count": 1 if passed else 0}
            (HERE / "retrieval_frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
        print(json.dumps(rows[-1]), flush=True)
        if role != "audit" and not passed:
            result["stopped_at"] = role
            break
    result["elapsed_seconds"] = time.perf_counter() - started
    result["diagnostics"] = diagnostics
    (HERE / "retrieval_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(HERE / "retrieval_predictions.npz", **arrays)


if __name__ == "__main__":
    main()
