"""Half-hour (6-step) block-mean residual correction on G."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import experts_base as ex
import round_common as rc

ROOT = Path(__file__).resolve().parent
BLOCK = 6  # 30 minutes


def block_means(arr: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """(H,C) -> pad to multiple of block then mean within blocks, broadcast back."""
    h, c = arr.shape
    pad = (-h) % block
    if pad:
        arr = np.pad(arr, ((0, pad), (0, 0)), mode="edge")
    n = arr.shape[0] // block
    bm = arr.reshape(n, block, c).mean(axis=1)
    return np.repeat(bm, block, axis=0)[:h]


def correct_block_mean(g: np.ndarray, expert: np.ndarray, alpha: float) -> np.ndarray:
    """Shift G so its block means move toward expert block means."""
    g_b = block_means(g)
    e_b = block_means(expert)
    return np.maximum(g + alpha * (e_b - g_b), 0.0)


def run():
    data = rc.Data()
    summary = []
    builders = {"seasonal": ex.seasonal_expert, "ct_or_seasonal": ex.ct_or_seasonal}
    for ename, builder in builders.items():
        for alpha in rc.ALPHAS:
            folds = []
            name = f"blockmean_{ename}_a{alpha}"
            for origin in rc.DEV:
                g = rc.load_G(origin)
                expert = builder(origin)
                pred = correct_block_mean(g, expert, alpha)
                y = data.values[origin : origin + rc.HORIZON]
                folds.append({"origin": origin, **rc.report_vs_reference(y, pred, g)})
            summary.append(
                {
                    "name": name,
                    "expert": name,
                    "kind": "block_mean",
                    "base_expert": ename,
                    "alpha": alpha,
                    "block": BLOCK,
                    **rc.aggregate_dev(folds),
                }
            )
            print("DONE", name, round(summary[-1]["mean_gain_percent"], 4), flush=True)

    for factor in rc.CALIBRATIONS:
        folds = []
        for origin in rc.DEV:
            g = rc.load_G(origin)
            pred = rc.calibrate(g, factor)
            y = data.values[origin : origin + rc.HORIZON]
            folds.append({"origin": origin, **rc.report_vs_reference(y, pred, g)})
        summary.append({"name": f"calibrate_{factor}", "kind": "calibration", "factor": factor, **rc.aggregate_dev(folds)})

    eligible = [r for r in summary if r.get("kind") == "block_mean" and (r.get("preferred_four_mean") or r.get("preferred_five_mean"))]
    frozen = sorted(eligible, key=lambda r: -r["mean_gain_percent"])[0] if eligible else None
    out = ROOT / "runs/block_mean/fuse_dev.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_unix": time.time(),
        "track": "block_mean",
        "summary": summary,
        "frozen_candidate": frozen,
        "upgrade_default_csv": bool(frozen),
        "status": rc.status_snapshot(),
    }
    rc.write(out, payload)
    print("BLOCK", "FROZEN" if frozen else "NO_FREEZE", flush=True)
    return payload


if __name__ == "__main__":
    run()
