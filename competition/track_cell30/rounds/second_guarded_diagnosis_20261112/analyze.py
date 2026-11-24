"""Read-only score/structure diagnosis; no training, Sunday observations or hidden labels."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFERENCE = HERE.parent / "guarded_affine_weekday_20261109/references"
METRICS = ("MAE", "RMSE", "MAPE", "masked_low", "masked_high")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    archive = ROOT / "official_history_20261111/official_submissions.csv"
    with archive.open(encoding="utf-8", newline="") as f:
        rows = [{**r, **{k: float(r[k]) for k in METRICS}}
                for r in csv.DictReader(f) if r["track"] == "cell30"]
    assert len(rows) == 20 and len({r["submission_id"] for r in rows}) == 20
    second = next(r for r in rows if r["file"] == "CELL30_20261108_SECOND_GUARDED.csv")
    trial23 = next(r for r in rows if "TRIAL23" in r["file"])
    best = {k: min(rows, key=lambda r: r[k]) for k in METRICS}
    boards = json.loads((HERE / "leaderboards.json").read_text(encoding="utf-8"))
    for item in boards["records"]:
        record = best[item["metric"]]
        assert record[item["metric"]] == item["value"]
        assert record["submitted_at"] == item["submitted_at"]
    front = [r for r in rows if not any(
        all(s[k] <= r[k] for k in METRICS) and any(s[k] < r[k] for k in METRICS)
        for s in rows if s is not r)]
    comparisons = [{"file": r["file"], "second_guarded_gain_vs_this_pct": {
        k: 100*(r[k]-second[k])/r[k] for k in METRICS}} for r in rows]

    plan = json.loads((REFERENCE / "plan.json").read_text(encoding="utf-8"))
    frames = []
    for item in plan["inputs"]:
        path = REFERENCE / "inputs" / item["filename"]
        assert sha(path) == item["sha256"]
        frames.append(pd.read_csv(path))
        scored = next(r for r in rows if r["file"] == item["filename"])
        np.testing.assert_array_equal([scored[k] for k in METRICS], item["metrics"])
    final_path = REFERENCE / "CELL30_20261108_SECOND_GUARDED.csv"
    assert sha(final_path) == plan["candidate_sha256"]
    final = pd.read_csv(final_path)
    assert all(list(f.columns) == list(final.columns) and f.iloc[:, 0].equals(final.iloc[:, 0]) for f in frames)
    predictions = np.stack([f.iloc[:, 1:].to_numpy(float) for f in frames])
    actual = final.iloc[:, 1:].to_numpy(float)
    weights = np.asarray(plan["weights"], dtype=float)
    replay = np.einsum("i,ijk->jk", weights, predictions)
    np.testing.assert_allclose(replay, actual, rtol=1e-13, atol=1e-7)
    assert abs(weights.sum()-1.) < 1e-12
    cosines = {}
    for item, prediction in zip(plan["inputs"], predictions):
        mse_distance = float(np.mean((actual-prediction)**2))
        # The identity recovers an uncentered error-vector cosine, NOT Pearson correlation.
        cross = (second["RMSE"]**2+item["metrics"][1]**2-mse_distance)/2
        cosines[item["name"]] = cross/(second["RMSE"]*item["metrics"][1])
    mask_delta = {k: trial23[k]-second[k] for k in ("masked_low", "masked_high")}
    result = {
        "as_of": "2026-11-12", "scope": "20 archived Cell30 official submissions; all five from each same file.",
        "score_source": "Authenticated portal history archive plus manually submitted Trial23 observed2026-11-12.",
        "archive_sha256": sha(archive), "metric_order": METRICS,
        "current_team_leaderboard_verification": boards,
        "best_per_metric": best, "official_pareto_front": front, "all_official_submissions": rows,
        "comparisons": comparisons, "comparison_sign": "Positive means Second Guarded has lower error than the row file.",
        "second_structure": {
            "source_sha256": sha(REFERENCE / "plan.json"),
            "source_weights": {r["name"]: float(w) for r, w in zip(plan["inputs"], weights)},
            "sum_weights": float(weights.sum()), "sum_abs_weights": float(abs(weights).sum()),
            "max_csv_replay_abs_error": float(abs(replay-actual).max()),
            "uncentered_error_cosine_not_Pearson": cosines,
            "cosine_assumptions": "Exact input identities, same hidden target rows/scorer; official RMSEs rounded to4decimals. Algebraic diagnosis only, not independent validation or a new trained model.",
            "causal_attribution_limit": "Signed weights and final scores establish structure and outcomes, not which individual component causes MAE/MAPE improvements. No new blend weights were fitted to portal scores."
        },
        "trial23_midband_diagnosis": {
            "masked_low_error_change_percentage_points": mask_delta["masked_low"],
            "masked_high_error_change_percentage_points": mask_delta["masked_high"],
            "conclusion": "Under identical targets and nested masked-MAPE definitions, 300000<=truth<1000000 MAPE necessarily regressed: overall>=300000 worsened while its>=1000000 subset improved. Magnitude, Cell and clock are not identifiable without subset counts/labels.",
            "sign_condition_verified": bool(mask_delta["masked_low"] > 0 and mask_delta["masked_high"] < 0)
        },
        "limits": [
            "Second Guarded includes test-feedback distribution calibration; exact historical replay unavailable.",
            "Historical score comparisons do not isolate model architecture effects; R81 official file is weekend-adapted, R83 official file is pure causal Sunday-upweighted.",
            "861/1150/1439 are repeatedly inspected historical windows, not a fresh blind test.",
            "No Sunday scores or observations used by this diagnosis. Existing historical models may have used observed Sunday.",
            "No optimization/training/model inference/official submission initiated; proposed experiments remain unrun."
        ]
    }
    (HERE / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"records": len(rows), "pareto_candidates": len(front),
                      "weights_l1": float(abs(weights).sum()), "replay_max_error": float(abs(replay-actual).max()),
                      "midband_regression_deduced": result["trial23_midband_diagnosis"]["sign_condition_verified"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
