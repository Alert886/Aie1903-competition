"""DEV-fit linear mixture of (matched, experts) with soft-peak×high gate; CONFIRM blind."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import experts_base as ex
import matched_residual_fuse as mrf
import round_common as rc

ROOT = Path(__file__).resolve().parent
EXPERT_NAMES = ["chronos", "ct", "seasonal"]


def _stack_experts(origin: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base = rc.load_matched(origin)
    gate = mrf.gate_soft_peak_high(origin, base).reshape(-1, 1)
    experts = np.stack([mrf.EXPERTS[n](origin) for n in EXPERT_NAMES], axis=-1)  # H,C,E
    return base, gate, experts


def mix(base: np.ndarray, gate: np.ndarray, experts: np.ndarray, weights: np.ndarray, cal: float) -> np.ndarray:
    """weights: (E,) nonnegative, sum <= 1; residual mixture in log1p space."""
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    s = float(w.sum())
    if s > 1.0:
        w = w / s
    lb = np.log1p(base)
    out = lb.copy()
    for i in range(len(EXPERT_NAMES)):
        le = np.log1p(np.maximum(experts[..., i], 0.0))
        out = out + w[i] * gate * (le - lb)
    return rc.calibrate(np.maximum(np.expm1(out), 0.0), cal)


def _mean_ratio_on_origins(origins, weights, cal: float) -> float:
    data = rc.Data()
    ratios = []
    for o in origins:
        base, gate, experts = _stack_experts(o)
        pred = mix(base, gate, experts, weights, cal)
        y = data.values[o : o + rc.HORIZON]
        row = rc.report_vs_reference(y, pred, base)
        ratios.append(row["mean_ratio"])
    return float(np.mean(ratios))


def fit_dev(cal: float = 1.0):
    """Minimize DEV mean_ratio vs matched; weights in [0,0.25]^3."""

    def objective(x):
        return _mean_ratio_on_origins(rc.DEV, x, cal)

    x0 = np.array([0.05, 0.05, 0.05], dtype=np.float64)
    bounds = [(0.0, 0.25)] * len(EXPERT_NAMES)
    res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 40})
    return {
        "weights": {n: float(w) for n, w in zip(EXPERT_NAMES, res.x)},
        "weight_vector": res.x.tolist(),
        "cal": cal,
        "dev_objective_mean_ratio": float(res.fun),
        "success": bool(res.success),
        "message": str(res.message),
    }


def eval_weights(origins, weight_vector, cal: float):
    data = rc.Data()
    folds = []
    for o in origins:
        base, gate, experts = _stack_experts(o)
        pred = mix(base, gate, experts, np.asarray(weight_vector), cal)
        y = data.values[o : o + rc.HORIZON]
        folds.append({"origin": o, **rc.report_vs_reference(y, pred, base)})
    return rc.aggregate_dev(folds)


def run():
    rc.verify_matched_csv()
    cals = [0.9995, 1.0, 1.0005]
    fits = []
    for cal in cals:
        fit = fit_dev(cal=cal)
        fit["dev"] = _slim(eval_weights(rc.DEV, fit["weight_vector"], cal))
        fits.append(fit)
        print(
            "FIT cal",
            cal,
            "w",
            fit["weights"],
            "DEV gain",
            round(fit["dev"]["mean_gain_percent"], 4),
            "five",
            fit["dev"]["preferred_five_mean"],
            flush=True,
        )

    # select on DEV only
    fits.sort(
        key=lambda f: (
            -int(f["dev"]["preferred_five_mean"] or f["dev"]["preferred_four_mean"]),
            -f["dev"]["mean_gain_percent"],
        )
    )
    best = fits[0]
    confirm = _slim(eval_weights(rc.CONFIRM, best["weight_vector"], best["cal"]))
    all_six = _slim(eval_weights(rc.ALL_SIX, best["weight_vector"], best["cal"]))
    best["confirm"] = confirm
    best["all_six"] = all_six
    best["confirm_pass"] = bool(confirm["preferred_four_mean"] or confirm["preferred_five_mean"])
    best["all_six_pass"] = bool(all_six["preferred_four_mean"] or all_six["preferred_five_mean"])
    best["triple_pass"] = bool(
        (best["dev"]["preferred_four_mean"] or best["dev"]["preferred_five_mean"])
        and best["confirm_pass"]
        and best["all_six_pass"]
    )
    best["name"] = (
        "learnable_logmix_"
        + "_".join(f"{k}{best['weights'][k]:.3f}" for k in EXPERT_NAMES)
        + f"_cal{best['cal']}"
    )
    print(
        "SELECTED",
        best["name"],
        "CONFIRM",
        round(confirm["mean_gain_percent"], 4),
        "pass",
        best["confirm_pass"],
        "triple",
        best["triple_pass"],
        flush=True,
    )

    out = ROOT / "runs/learnable_gate/fuse_dev.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_unix": time.time(),
        "track": "learnable_gate",
        "protocol": "LBFGS_weights_on_DEV_then_blind_CONFIRM",
        "base": "matched_mean_exclude_M6",
        "experts": EXPERT_NAMES,
        "fits": fits,
        "frozen_candidate": best if best["triple_pass"] else None,
        "dev_selected_blind": best,
        "upgrade_default_csv": bool(best["triple_pass"]),
        "status": rc.status_snapshot(),
    }
    rc.write(out, payload)
    if payload["frozen_candidate"]:
        rc.write(ROOT / "runs/learnable_gate/frozen.json", {"selected": [best], "upgrade": True})
        print("FROZEN", best["name"], flush=True)
    else:
        print("NO_FREEZE", flush=True)
    return payload


def _slim(agg: dict) -> dict:
    return {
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
            }
            for f in agg["folds"]
        ],
    }


if __name__ == "__main__":
    run()
