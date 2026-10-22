"""Fixed-alpha fusion of expert .npy predictions onto current G."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import round_common as rc

ROOT = Path(__file__).resolve().parent


def fuse_track(track: str, expert_loader, expert_names: list[str], out_name: str = "fuse_dev.json"):
    """expert_loader(name, origin) -> (289,217) array."""
    data = rc.Data()
    summary = []
    for name in expert_names:
        for alpha in rc.ALPHAS:
            folds = []
            ok = True
            for origin in rc.DEV:
                try:
                    expert = expert_loader(name, origin)
                except Exception as exc:
                    ok = False
                    print("SKIP", name, origin, exc, flush=True)
                    break
                g = rc.load_G(origin)
                assert g is not None, f"missing G at {origin}"
                pred = rc.blend(g, expert, alpha)
                y = data.values[origin : origin + rc.HORIZON]
                folds.append({"origin": origin, **rc.report_vs_reference(y, pred, g)})
            if not ok or len(folds) < 2:
                continue
            agg = rc.aggregate_dev(folds)
            summary.append({"name": f"{name}_alpha{alpha}", "expert": name, "alpha": alpha, **agg})
    for factor in rc.CALIBRATIONS:
        folds = []
        for origin in rc.DEV:
            g = rc.load_G(origin)
            pred = rc.calibrate(g, factor)
            y = data.values[origin : origin + rc.HORIZON]
            folds.append({"origin": origin, **rc.report_vs_reference(y, pred, g)})
        summary.append({"name": f"calibrate_{factor}", "kind": "calibration", "factor": factor, **rc.aggregate_dev(folds)})
    eligible = [r for r in summary if r.get("expert") and (r.get("preferred_four_mean") or r.get("preferred_five_mean"))]
    frozen = sorted(eligible, key=lambda r: -r["mean_gain_percent"])[0] if eligible else None
    out = ROOT / "runs" / track / out_name
    payload = {
        "created_unix": time.time(),
        "track": track,
        "summary": summary,
        "frozen_candidate": frozen,
        "upgrade_default_csv": bool(frozen),
        "status": rc.status_snapshot(),
    }
    rc.write(out, payload)
    if frozen:
        rc.write(ROOT / "runs" / track / "frozen.json", {"selected": [frozen], "upgrade": True})
        print("FROZEN", track, frozen["name"], round(frozen["mean_gain_percent"], 6), flush=True)
    else:
        print("NO_FREEZE", track, flush=True)
    return payload
