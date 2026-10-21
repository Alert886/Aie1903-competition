"""Residual / gated fusion onto GitHub matched_mean; DEV fit, CONFIRM blind."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import experts_base as ex
import round_common as rc

ROOT = Path(__file__).resolve().parent
ALPHAS = [0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]
CALS = [0.999, 0.9993, 0.9995, 0.9997, 1.0, 1.0005]
SPACES = ("linear", "log1p")


def soft_peak(hours: np.ndarray) -> np.ndarray:
    w = np.exp(-0.5 * ((hours - 10) / 2.5) ** 2) + np.exp(-0.5 * ((hours - 19) / 2.5) ** 2)
    return np.clip(w / np.maximum(w.max(), 1e-12), 0.0, 1.0)


def gate_none(origin: int, base: np.ndarray) -> np.ndarray:
    return np.ones(rc.HORIZON, dtype=np.float64)


def gate_soft_peak(origin: int, base: np.ndarray) -> np.ndarray:
    return soft_peak(ex.hour_of_horizon(origin))


def gate_soft_peak_high(origin: int, base: np.ndarray) -> np.ndarray:
    level = base.mean(axis=1)
    return soft_peak(ex.hour_of_horizon(origin)) * (level >= float(np.median(level))).astype(np.float64)


def gate_high(origin: int, base: np.ndarray) -> np.ndarray:
    level = base.mean(axis=1)
    return (level >= float(np.median(level))).astype(np.float64)


GATES = {
    "none": gate_none,
    "soft_peak": gate_soft_peak,
    "soft_peak_high": gate_soft_peak_high,
    "high": gate_high,
}


def expert_seasonal(origin: int) -> np.ndarray:
    return ex.seasonal_expert(origin)


def expert_chronos(origin: int) -> np.ndarray:
    return rc.cache_ct("chronos", origin)


def expert_timesfm(origin: int) -> np.ndarray:
    return rc.cache_ct("timesfm", origin)


def expert_ct(origin: int) -> np.ndarray:
    return 0.5 * (rc.cache_ct("chronos", origin) + rc.cache_ct("timesfm", origin))


def expert_G(origin: int) -> np.ndarray:
    g = rc.load_G(origin)
    assert g is not None
    return g


EXPERTS = {
    "seasonal": expert_seasonal,
    "chronos": expert_chronos,
    "timesfm": expert_timesfm,
    "ct": expert_ct,
    "G": expert_G,
}


def blend(base: np.ndarray, expert: np.ndarray, alpha: float, gate: np.ndarray, space: str) -> np.ndarray:
    w = np.asarray(gate, dtype=np.float64).reshape(-1, 1)
    if space == "linear":
        return np.maximum(base + alpha * w * (expert - base), 0.0)
    if space == "log1p":
        lb = np.log1p(base)
        le = np.log1p(np.maximum(expert, 0.0))
        return np.maximum(np.expm1(lb + alpha * w * (le - lb)), 0.0)
    raise ValueError(space)


_CACHE: dict = {}


def _cached(origin: int, expert: str):
    key = (origin, expert)
    if key not in _CACHE:
        _CACHE[key] = {
            "base": rc.load_matched(origin),
            "expert": EXPERTS[expert](origin),
        }
    return _CACHE[key]


def predict(origin: int, expert: str, gate: str, space: str, alpha: float, cal: float) -> np.ndarray:
    pack = _cached(origin, expert)
    base = pack["base"]
    e = pack["expert"]
    g = GATES[gate](origin, base)
    return rc.calibrate(blend(base, e, alpha, g, space), cal)


def _eval(origins, expert, gate, space, alpha, cal):
    data = rc.Data()
    folds = []
    for o in origins:
        pack = _cached(o, expert)
        base = pack["base"]
        y = data.values[o : o + rc.HORIZON]
        pred = predict(o, expert, gate, space, alpha, cal)
        folds.append({"origin": o, **rc.report_vs_reference(y, pred, base)})
    return rc.aggregate_dev(folds)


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
                "metric_gain_percent": f["metric_gain_percent"],
            }
            for f in agg["folds"]
        ],
    }


def run():
    rc.verify_matched_csv()
    assert rc.chronos_timesfm_available(), "chronos/timesfm cache required"

    summary = []
    # Keep grid tractable: not every expert × gate × space × alpha × cal
    # Priority: chronos/ct/seasonal with soft_peak_high + log1p; linear as control.
    recipes = []
    for expert in ("chronos", "ct", "seasonal", "timesfm", "G"):
        for gate in ("soft_peak_high", "soft_peak", "high", "none"):
            for space in SPACES:
                recipes.append((expert, gate, space))

    for expert, gate, space in recipes:
        for alpha in ALPHAS:
            for cal in CALS:
                name = f"matched__{expert}__{gate}__{space}__a{alpha}__cal{cal}"
                dev = _slim(_eval(rc.DEV, expert, gate, space, alpha, cal))
                row = {
                    "name": name,
                    "expert": expert,
                    "gate": gate,
                    "space": space,
                    "alpha": alpha,
                    "cal": cal,
                    "dev": dev,
                    "mean_gain_percent": dev["mean_gain_percent"],
                    "preferred_four_mean": dev["preferred_four_mean"],
                    "preferred_five_mean": dev["preferred_five_mean"],
                    "metric_wins": dev["metric_wins"],
                }
                summary.append(row)

    # DEV-only selection (no peeking at CONFIRM)
    eligible = [
        r
        for r in summary
        if r["dev"]["preferred_four_mean"] or r["dev"]["preferred_five_mean"]
    ]
    eligible.sort(key=lambda r: (-int(r["dev"]["preferred_five_mean"]), -r["dev"]["mean_gain_percent"]))
    selected = eligible[0] if eligible else None

    blind = None
    if selected:
        confirm = _slim(
            _eval(
                rc.CONFIRM,
                selected["expert"],
                selected["gate"],
                selected["space"],
                selected["alpha"],
                selected["cal"],
            )
        )
        all_six = _slim(
            _eval(
                rc.ALL_SIX,
                selected["expert"],
                selected["gate"],
                selected["space"],
                selected["alpha"],
                selected["cal"],
            )
        )
        selected["confirm"] = confirm
        selected["all_six"] = all_six
        selected["confirm_pass"] = bool(confirm["preferred_four_mean"] or confirm["preferred_five_mean"])
        selected["all_six_pass"] = bool(all_six["preferred_four_mean"] or all_six["preferred_five_mean"])
        selected["triple_pass"] = bool(
            (selected["dev"]["preferred_four_mean"] or selected["dev"]["preferred_five_mean"])
            and selected["confirm_pass"]
            and selected["all_six_pass"]
        )
        blind = selected
        print(
            "SELECTED",
            selected["name"],
            "DEV",
            round(selected["dev"]["mean_gain_percent"], 4),
            "CONFIRM",
            round(confirm["mean_gain_percent"], 4),
            "pass",
            selected["confirm_pass"],
            "ALL",
            round(all_six["mean_gain_percent"], 4),
            "triple",
            selected["triple_pass"],
            flush=True,
        )
    else:
        print("NO_DEV_ELIGIBLE", flush=True)

    # Top DEV candidates for inspection (even if none pass confirm)
    top_dev = sorted(summary, key=lambda r: -r["dev"]["mean_gain_percent"])[:15]

    out = ROOT / "runs/matched_residual/fuse_dev.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_unix": time.time(),
        "track": "matched_residual",
        "protocol": "fit_on_DEV_only_then_blind_CONFIRM",
        "base": "matched_mean_exclude_M6",
        "n_recipes": len(summary),
        "n_dev_eligible": len(eligible),
        "top_dev": [
            {
                "name": r["name"],
                "dev_gain": r["dev"]["mean_gain_percent"],
                "preferred_five": r["dev"]["preferred_five_mean"],
                "preferred_four": r["dev"]["preferred_four_mean"],
            }
            for r in top_dev
        ],
        "frozen_candidate": blind if (blind and blind.get("triple_pass")) else None,
        "dev_selected_blind": blind,
        "upgrade_default_csv": bool(blind and blind.get("triple_pass")),
        "status": rc.status_snapshot(),
        "summary_eligible_dev": eligible[:20],
    }
    rc.write(out, payload)
    if payload["frozen_candidate"]:
        rc.write(
            ROOT / "runs/matched_residual/frozen.json",
            {"selected": [payload["frozen_candidate"]], "upgrade": True},
        )
        print("FROZEN", payload["frozen_candidate"]["name"], flush=True)
    else:
        print("NO_FREEZE", flush=True)
    return payload


if __name__ == "__main__":
    run()
