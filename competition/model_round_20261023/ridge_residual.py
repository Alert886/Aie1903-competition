"""Prefix-safe per-horizon ridge residual on log1p(y)-log1p(G) using earlier DEV origins only.

For each target origin, fit on other DEV origins that are strictly earlier? Actually DEV are not nested
safely for mutual use. Safer: fit ridge on a rolling history window before each origin using
seasonal-vs-history residual proxy — skip mutual DEV leakage.

Here we use only past history before `origin`: for each cell, fit a tiny ridge from
[seasonal_log - g_log proxies built from history] is complex. Simpler honest baseline:
leave-one-origin-out among DEV is leaky for CONFIRM. So this track only reports DEV LOO
as diagnostic, and does not freeze.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import experts_base as ex
import round_common as rc

ROOT = Path(__file__).resolve().parent


def _log_resid(y, g):
    return np.log1p(y) - np.log1p(g)


def run():
    data = rc.Data()
    # Diagnostic only: DEV leave-one-out ridge on flattened (horizon,) mean residual toward seasonal
    summary = []
    for alpha in [0.05, 0.1, 0.2]:
        folds = []
        for hold in rc.DEV:
            # fit mean log residual (seasonal - G) scale on other DEV vs truth
            scales = []
            for o in rc.DEV:
                if o == hold:
                    continue
                g = rc.load_G(o)
                y = data.values[o : o + rc.HORIZON]
                e = ex.seasonal_expert(o)
                # scalar: how much of (log e - log g) explains (log y - log g)
                num = np.sum(_log_resid(y, g) * _log_resid(e, g))
                den = np.sum(_log_resid(e, g) ** 2) + 1e-8
                scales.append(num / den)
            scale = float(np.mean(scales)) if scales else 0.0
            g = rc.load_G(hold)
            e = ex.seasonal_expert(hold)
            lg = np.log1p(g)
            le = np.log1p(np.maximum(e, 0))
            pred = np.maximum(np.expm1(lg + alpha * scale * (le - lg)), 0)
            y = data.values[hold : hold + rc.HORIZON]
            folds.append({"origin": hold, **rc.report_vs_reference(y, pred, g), "fit_scale": scale})
        agg = rc.aggregate_dev(folds)
        summary.append(
            {
                "name": f"ridge_loo_seasonal_a{alpha}",
                "expert": f"ridge_loo_seasonal_a{alpha}",
                "alpha": alpha,
                "diagnostic_only": True,
                **agg,
            }
        )
        print("RIDGE", alpha, round(agg["mean_gain_percent"], 4), "wins", agg["metric_wins"], "four", agg["preferred_four_mean"], flush=True)

    out = ROOT / "runs/ridge/fuse_dev.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rc.write(
        out,
        {
            "created_unix": time.time(),
            "track": "ridge_residual_diagnostic",
            "summary": summary,
            "frozen_candidate": None,
            "upgrade_default_csv": False,
            "note": "DEV LOO diagnostic only; not used for freeze due to protocol caution",
        },
    )
    print("NO_FREEZE ridge", flush=True)


if __name__ == "__main__":
    run()
