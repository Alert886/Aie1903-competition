"""Log-space soft-peak × high-traffic seasonal blend onto G, with tiny calibrate."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import experts_base as ex
import round_common as rc

ROOT = Path(__file__).resolve().parent
ALPHAS = [0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.06, 0.08]
CALS = [0.9993, 0.9995, 0.9997, 0.9998, 1.0]


def soft_peak(hours: np.ndarray) -> np.ndarray:
    w = np.exp(-0.5 * ((hours - 10) / 2.5) ** 2) + np.exp(-0.5 * ((hours - 19) / 2.5) ** 2)
    return np.clip(w / np.maximum(w.max(), 1e-12), 0, 1)


def soft_high_gate(origin: int, g: np.ndarray) -> np.ndarray:
    return soft_peak(ex.hour_of_horizon(origin)) * (
        g.mean(axis=1) >= float(np.median(g.mean(axis=1)))
    ).astype(np.float64)


def log_blend(g: np.ndarray, expert: np.ndarray, alpha: float, gate: np.ndarray) -> np.ndarray:
    lg = np.log1p(g)
    le = np.log1p(np.maximum(expert, 0.0))
    w = np.asarray(gate, dtype=np.float64).reshape(-1, 1)
    return np.maximum(np.expm1(lg + alpha * w * (le - lg)), 0.0)


def predict(origin: int, alpha: float, cal: float) -> np.ndarray:
    g = rc.load_G(origin)
    assert g is not None
    expert = ex.seasonal_expert(origin)
    gate = soft_high_gate(origin, g)
    return rc.calibrate(log_blend(g, expert, alpha, gate), cal)


def _eval(origins, alpha, cal):
    data = rc.Data()
    folds = []
    for o in origins:
        g = rc.load_G(o)
        y = data.values[o : o + rc.HORIZON]
        folds.append({"origin": o, **rc.report_vs_reference(y, predict(o, alpha, cal), g)})
    return rc.aggregate_dev(folds)


def run():
    summary = []
    for alpha in ALPHAS:
        for cal in CALS:
            name = f"log_softpeak_high_seasonal_a{alpha}_cal{cal}"
            row = {
                "name": name,
                "expert": name,
                "kind": "log_softpeak_high_cal",
                "alpha": alpha,
                "cal": cal,
            }
            for split, origins in [("dev", rc.DEV), ("confirm", rc.CONFIRM), ("all_six", rc.ALL_SIX)]:
                agg = _eval(origins, alpha, cal)
                row[split] = {
                    "mean_gain_percent": agg["mean_gain_percent"],
                    "metric_gain_percent": agg["metric_gain_percent"],
                    "metric_wins": agg["metric_wins"],
                    "improved_folds": agg["improved_folds"],
                    "preferred_four_mean": agg["preferred_four_mean"],
                    "preferred_five_mean": agg["preferred_five_mean"],
                    "folds": [
                        {
                            "origin": f["origin"],
                            "mean_gain_percent": f["mean_gain_percent"],
                            "improved_metrics": f["improved_metrics"],
                            "worst_ratio": f["worst_ratio"],
                            "metric_gain_percent": f["metric_gain_percent"],
                        }
                        for f in agg["folds"]
                    ],
                }
            row["triple_pass"] = bool(
                (row["dev"]["preferred_four_mean"] or row["dev"]["preferred_five_mean"])
                and (row["confirm"]["preferred_four_mean"] or row["confirm"]["preferred_five_mean"])
                and (row["all_six"]["preferred_four_mean"] or row["all_six"]["preferred_five_mean"])
            )
            # fuse_track-compatible fields from DEV
            row.update(
                {
                    "mean_gain_percent": row["dev"]["mean_gain_percent"],
                    "metric_gain_percent": row["dev"]["metric_gain_percent"],
                    "metric_wins": row["dev"]["metric_wins"],
                    "improved_folds": row["dev"]["improved_folds"],
                    "preferred_four_mean": row["dev"]["preferred_four_mean"],
                    "preferred_five_mean": row["dev"]["preferred_five_mean"],
                    "folds": row["dev"]["folds"],
                }
            )
            summary.append(row)
            print(
                "RECIPE",
                name,
                "triple",
                row["triple_pass"],
                "ALL",
                round(row["all_six"]["mean_gain_percent"], 4),
                flush=True,
            )

    triples = [r for r in summary if r["triple_pass"]]
    triples.sort(key=lambda r: -r["all_six"]["mean_gain_percent"])
    frozen = triples[0] if triples else None

    out = ROOT / "runs/log_softpeak/fuse_dev.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_unix": time.time(),
        "track": "log_softpeak_high_cal",
        "summary": summary,
        "triple_passers": [r["name"] for r in triples],
        "frozen_candidate": frozen,
        "upgrade_default_csv": bool(frozen),
        "status": rc.status_snapshot(),
    }
    rc.write(out, payload)
    if frozen:
        rc.write(ROOT / "runs/log_softpeak/frozen.json", {"selected": [frozen], "upgrade": True})
        print(
            "FROZEN",
            frozen["name"],
            "ALL_SIX",
            round(frozen["all_six"]["mean_gain_percent"], 6),
            flush=True,
        )
    else:
        print("NO_FREEZE", flush=True)
    return payload


if __name__ == "__main__":
    run()
