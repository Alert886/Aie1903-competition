"""Time-of-day / traffic-level gated blend of seasonal or C/T expert onto G."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import experts_base as ex
import round_common as rc

ROOT = Path(__file__).resolve().parent
ALPHAS = rc.ALPHAS


def _gate_mask_tod(hours: np.ndarray, mode: str) -> np.ndarray:
    """(289,) bool-ish weights in {0,1}."""
    h = hours
    if mode == "peak":  # 8-12, 17-21
        return ((h >= 8) & (h < 12)) | ((h >= 17) & (h < 21))
    if mode == "offpeak":
        return ~(((h >= 8) & (h < 12)) | ((h >= 17) & (h < 21)))
    if mode == "night":
        return (h >= 0) & (h < 6)
    raise ValueError(mode)


def _gate_mask_traffic(level: np.ndarray, mode: str) -> np.ndarray:
    med = float(np.median(level))
    if mode == "high":
        return level >= med
    if mode == "low":
        return level < med
    raise ValueError(mode)


def gated_blend(g: np.ndarray, expert: np.ndarray, alpha: float, gate: np.ndarray) -> np.ndarray:
    gate = gate.astype(np.float64).reshape(-1, 1)
    delta = expert - g
    return np.maximum(g + alpha * gate * delta, 0.0)


def run():
    data = rc.Data()
    summary = []
    expert_builders = {
        "seasonal": ex.seasonal_expert,
        "ct_or_seasonal": ex.ct_or_seasonal,
    }
    recipes = []
    for ename in expert_builders:
        for mode in ("peak", "offpeak", "night"):
            recipes.append(("tod", ename, mode))
        for mode in ("high", "low"):
            recipes.append(("traffic", ename, mode))

    for kind, ename, mode in recipes:
        for alpha in ALPHAS:
            folds = []
            name = f"gate_{kind}_{mode}_{ename}_a{alpha}"
            for origin in rc.DEV:
                g = rc.load_G(origin)
                assert g is not None
                expert = expert_builders[ename](origin)
                if kind == "tod":
                    gate = _gate_mask_tod(ex.hour_of_horizon(origin), mode)
                else:
                    gate = _gate_mask_traffic(ex.traffic_level_from_g(g), mode)
                pred = gated_blend(g, expert, alpha, gate)
                y = data.values[origin : origin + rc.HORIZON]
                folds.append({"origin": origin, **rc.report_vs_reference(y, pred, g)})
            summary.append(
                {
                    "name": name,
                    "expert": name,
                    "kind": "gated",
                    "gate_kind": kind,
                    "gate_mode": mode,
                    "base_expert": ename,
                    "alpha": alpha,
                    **rc.aggregate_dev(folds),
                }
            )
            print("DONE", name, round(summary[-1]["mean_gain_percent"], 4), flush=True)

    # calibration controls
    for factor in rc.CALIBRATIONS:
        folds = []
        for origin in rc.DEV:
            g = rc.load_G(origin)
            pred = rc.calibrate(g, factor)
            y = data.values[origin : origin + rc.HORIZON]
            folds.append({"origin": origin, **rc.report_vs_reference(y, pred, g)})
        summary.append({"name": f"calibrate_{factor}", "kind": "calibration", "factor": factor, **rc.aggregate_dev(folds)})

    eligible = [r for r in summary if r.get("kind") == "gated" and (r.get("preferred_four_mean") or r.get("preferred_five_mean"))]
    frozen = sorted(eligible, key=lambda r: -r["mean_gain_percent"])[0] if eligible else None
    out = ROOT / "runs/gated/fuse_dev.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_unix": time.time(),
        "track": "gated_tod_traffic",
        "summary": summary,
        "frozen_candidate": frozen,
        "upgrade_default_csv": bool(frozen),
        "status": rc.status_snapshot(),
    }
    rc.write(out, payload)
    print("GATED", "FROZEN" if frozen else "NO_FREEZE", flush=True)
    return payload


if __name__ == "__main__":
    run()
