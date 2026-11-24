"""Test TimeGPT as a guarded high-flow expert with a pre-Friday lock."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from request_forecasts import HERE, ROOT, WEEKDAY_SHA, choose_grids, digest


BASE_ROUND = HERE.parent / "eight_phase_sealed_20261109"
sys.path.insert(0, str(BASE_ROUND))
import segment_experiment as base


METRICS = base.METRICS
DEV = base.DEV
FRIDAY = base.HOLDOUT
FINAL = base.FINAL
INPUT = HERE / "inputs"
OUTPUT = HERE / "results"
EPSILON = 1e-10


@dataclass
class Panel:
    origin: int
    y: np.ndarray | None
    p: np.ndarray
    tg: np.ndarray
    columns: np.ndarray
    anchor: np.ndarray
    tiny: np.ndarray
    minutes: np.ndarray


def named(values):
    return dict(zip(METRICS, (float(v) for v in values)))


def compare(y, before, after):
    a = base.metrics(y, before)
    b = base.metrics(y, after)
    changes = 100 * (b / a - 1)
    return {"baseline": named(a), "candidate": named(b), "change_pct": named(changes),
            "core_both_improved": bool(np.all(changes[:2] < -1e-7)),
            "three_non_degrading": bool(np.all(changes[2:] <= EPSILON))}


def load_panels(origins):
    train, template, _ = base.read_inputs(
        ROOT / "round66_grid273_sunday_protocol_20261104/weekday_train.csv",
        ROOT / "portal_routes_20261031/data/grid273/grid_test.csv",
        BASE_ROUND / "inputs/weekday_bank.npz",
    )
    source = json.loads((INPUT / "manifest.json").read_text(encoding="utf-8"))
    grids = choose_grids(train)
    if source["weekday_sha256"] != WEEKDAY_SHA or source["grids"] != grids:
        raise ValueError("TimeGPT panel does not match Monday's frozen selection")
    cols = train.columns.get_indexer(grids)
    settings = BASE_ROUND / "results/selection.json"
    risk_settings = BASE_ROUND / "results/mask_selection.json"
    frozen = json.loads(settings.read_text(encoding="utf-8"))
    repair = json.loads(risk_settings.read_text(encoding="utf-8"))
    baseline_report = json.loads((BASE_ROUND / "results/evaluation.json").read_text(encoding="utf-8"))
    if (digest(settings) != baseline_report["selection_sha256"]
            or digest(risk_settings) != baseline_report["mask_selection_sha256"]
            or repair["base_selection_sha256"] != digest(settings)
            or frozen["bank_sha256"] != digest(BASE_ROUND / "inputs/weekday_bank.npz")):
        raise ValueError("Latest weekday baseline locks changed")
    config = repair["selected"]
    snapshots = {}
    with np.load(BASE_ROUND / "inputs/weekday_bank.npz") as raw:
        for origin in base.ORIGINS:
            if origin <= max(origins):
                snapshots[origin] = base.snapshot(raw, train, origin)
    panels = {}
    for origin in origins:
        history = source["origins"][str(origin)]
        path = INPUT / f"timegpt_{origin}.npy"
        if (digest(path) != history["forecast_sha256"] or history["last_input"] != str(train.index[origin - 1])
                or history["input_points"] != origin * len(grids)
                or history["forecast_start"] != str(pd.Timestamp(train.index[origin - 1]) + pd.Timedelta(minutes=5))):
            raise ValueError(f"TimeGPT origin or file identity changed at {origin}")
        tg = np.load(path, allow_pickle=False)
        if tg.shape != (289, len(grids)) or not np.isfinite(tg).all() or np.any(tg < 0):
            raise ValueError(f"Invalid TimeGPT forecast at {origin}")
        heads = base.fit_predict(snapshots, train, origin)[0][repair["parent"]]
        s = snapshots[origin]
        p = base.repaired_forecast(base.masked_directions(s, heads, repair["core"], config["trust"],
                                                        config["clock_mix"]), config["strength"])
        n = 289 if origin == FINAL else min(len(train) - origin, 288)
        y = None if origin == FINAL else train.iloc[origin:origin + n].to_numpy(float)
        if origin == FRIDAY:
            observed = np.array([baseline_report["friday"]["mask_repair"][name] for name in METRICS])
            np.testing.assert_allclose(base.metrics(y, p[:n]), observed, rtol=1e-12)
        if origin == FINAL:
            official = BASE_ROUND / "results" / baseline_report["formal"]["file"]
            if digest(official) != baseline_report["formal"]["sha256"]:
                raise ValueError("The incumbent 1728 CSV changed")
            np.testing.assert_allclose(p, pd.read_csv(official, index_col=0).to_numpy(float),
                                       rtol=1e-14, atol=1e-9)
        panels[origin] = Panel(origin, y, p[:n], tg[:n], cols,
                               s["base"][:n, cols], s["p_tiny"][:n, cols], s["minutes"][:n])
    return panels, template, source


def directions(panel, thresholds, by_time):
    p = panel.p[:, panel.columns]
    raw = panel.tg - p
    # Protect likely collapses, and make large relative disagreements less influential.
    trust = base.gate(p / np.maximum(panel.anchor, 1.), .35, .75) * (
        1. - base.gate(panel.tiny, .02, .18))
    trust *= base.gate(np.minimum(panel.tg, p) / np.maximum(np.maximum(panel.tg, p), 1.), .12, .55)
    rises = [base.gate(p, lo, hi) for lo, hi in thresholds]
    bands = [*(a - b for a, b in zip(rises, rises[1:])), rises[-1]]
    clipped = np.clip(raw, -.42 * p, .55 * p)
    night = ((panel.minutes >= 1200) | (panel.minutes < 60))[:, None]
    times = (("day", ~night), ("night", night)) if by_time else (("all", 1.),)
    names, moves = [], []
    for i, band in enumerate(bands):
        for label, time in times:
            for direction, active in (("down", raw < 0), ("up", raw >= 0)):
                names.append(f"{i}:{label}:{direction}")
                moves.append(trust * band * time * active * clipped)
    return np.stack(moves, axis=-1), names


class ExactLoss:
    def __init__(self, panel, design):
        y = panel.y[:, panel.columns].ravel()
        self.reference = base.metrics(panel.y, panel.p)
        self.old_error = (panel.p[:, panel.columns].ravel() - y)
        self.design = np.ascontiguousarray(design.reshape(-1, design.shape[-1]))
        n = panel.y.size
        self.total_n = n
        self.weights = np.zeros((4, len(y)))
        self.weights[0] = 1. / n
        for row, cutoff in enumerate((0, 1e4, 1e5), start=1):
            sel = y > 0 if cutoff == 0 else y >= cutoff
            full = panel.y > 0 if cutoff == 0 else panel.y >= cutoff
            self.weights[row, sel] = 100. / (full.sum() * y[sel])
        self.cached = None

    def evaluate(self, x):
        if self.cached is not None and np.array_equal(self.cached[0], x):
            return self.cached[1:]
        e = self.old_error + self.design @ x
        change = np.abs(e) - np.abs(self.old_error)
        result = np.insert(self.weights @ change, 1, 0.) + self.reference
        result[1] = np.sqrt(self.reference[1] ** 2 + np.dot(e - self.old_error, e + self.old_error) / self.total_n)
        jac = np.insert(self.weights * np.sign(e), 1, e / (self.total_n * result[1]), axis=0) @ self.design
        self.cached = (x.copy(), result / self.reference, jac / self.reference[:, None])
        return self.cached[1:]


def predict(panel, design, coefficients):
    forecast = panel.p.copy()
    forecast[:, panel.columns] = np.maximum(forecast[:, panel.columns] + design @ coefficients, 0.)
    return forecast


def solve(panels, threshold, by_time, cap):
    design = {o: directions(p, threshold, by_time) for o, p in panels.items()}
    names = design[DEV[0]][1]
    risks = {o: ExactLoss(panels[o], design[o][0]) for o in DEV}
    w = np.array([.50, .50])

    def objective(x):
        vals, jac = map(np.array, zip(*(risk.evaluate(x) for risk in risks.values())))
        return (float(np.mean(vals[:, :2] @ w) + .000025 * (x @ x)),
                (w @ jac[:, :2, :]).mean(axis=0) + .00005 * x)

    def guard(x):
        return np.concatenate([1. - risk.evaluate(x)[0] for risk in risks.values()])

    def guard_jac(x):
        return -np.concatenate([risk.evaluate(x)[1] for risk in risks.values()])

    result = minimize(objective, np.zeros(len(names)), jac=True, method="SLSQP",
                      bounds=[(0., cap)] * len(names),
                      constraints=[{"type": "ineq", "fun": guard, "jac": guard_jac}],
                      options={"maxiter": 125, "ftol": 1e-13})
    x = result.x
    per = {str(o): compare(panels[o].y, panels[o].p, predict(panels[o], design[o][0], x)) for o in DEV}
    valid = all(row["core_both_improved"] and row["three_non_degrading"] for row in per.values())
    worst = max(np.mean([row["change_pct"][k] for k in METRICS[:2]]) for row in per.values())
    return {"thresholds": threshold, "by_time": by_time, "cap": cap,
            "coefficients": dict(zip(names, x)), "optimizer_converged": bool(result.success),
            "fits": per, "eligible": bool(valid), "worst_core_change": float(worst)}


def solo(panel):
    return compare(panel.y[:, panel.columns], panel.p[:, panel.columns], panel.tg)


def heuristic(panel):
    p = panel.p.copy()
    sub = p[:, panel.columns]
    weights = .5 * base.gate(np.log10(np.maximum(sub, 1.)), 4., 5.)
    p[:, panel.columns] = (1. - weights) * sub + weights * panel.tg
    return compare(panel.y, panel.p, p)


def frozen_forecast(panel, frozen):
    if frozen is None:
        return panel.p
    d, names = directions(panel, frozen["thresholds"], frozen["by_time"])
    return predict(panel, d, np.array([frozen["coefficients"][name] for name in names]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--select", action="store_true")
    stage.add_argument("--evaluate", action="store_true")
    stage.add_argument("--export", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock_path = OUTPUT / "selection.json"
    report_path = OUTPUT / "evaluation.json"
    if args.select:
        if lock_path.exists():
            raise FileExistsError("Selection already locked")
        panels, _, _ = load_panels(DEV)
        trials = []
        for threshold in (((1e5, 4e5), (8e5, 1.8e6), (2.7e6, 5e6)),
                          ((3e5, 8e5), (1.3e6, 2.5e6), (4e6, 7e6))):
            for by_time in (False, True):
                for cap in (.40, .70):
                    trials.append(solve(panels, threshold, by_time, cap))
        choices = [trial for trial in trials if trial["eligible"]]
        picked = min(choices, key=lambda trial: trial["worst_core_change"], default=None)
        doc = {"chosen": picked, "trials": trials, "dev_origins": DEV, "check_origin": FRIDAY,
               "solo": {str(o): solo(panels[o]) for o in DEV},
               "heuristic": {str(o): heuristic(panels[o]) for o in DEV}}
        lock_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(json.dumps({"chosen": picked, "solo": doc["solo"]}, indent=2), flush=True)
        return
    locked = json.loads(lock_path.read_text(encoding="utf-8"))
    picked = locked["chosen"]
    if args.evaluate:
        panels, _, _ = load_panels((FRIDAY,))
        panel = panels[FRIDAY]
        output = compare(panel.y, panel.p, frozen_forecast(panel, picked))
        eligible = (picked is not None and output["core_both_improved"] and output["three_non_degrading"])
        report = {"selection_sha256": digest(lock_path), "friday_solo_on_48": solo(panel),
                  "friday_heuristic_all_273": heuristic(panel), "friday_locked_all_273": output,
                  "eligible_for_formal": eligible, "friday_cutoff": "2024-12-05 23:55:00"}
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return
    check = json.loads(report_path.read_text(encoding="utf-8"))
    if not check["eligible_for_formal"] or digest(lock_path) != check["selection_sha256"]:
        raise ValueError("The unchanged lock must pass Friday before export")
    panels, template, _ = load_panels((FINAL,))
    p = frozen_forecast(panels[FINAL], picked)
    path = OUTPUT / "grid273_WEEKDAY_TIMEGPT_GUARDED_1728.csv"
    pd.DataFrame(p, index=template.index, columns=template.columns).to_csv(path, float_format="%.12f")
    reread = pd.read_csv(path, index_col=0)
    np.testing.assert_allclose(reread.to_numpy(), p, rtol=1e-14, atol=1e-9)
    if (not reread.index.equals(template.index) or not reread.columns.equals(template.columns)
            or not np.isfinite(p).all() or np.any(p < 0)):
        raise ValueError("Official forecast axes changed")
    outside = np.setdiff1d(np.arange(p.shape[1]), panels[FINAL].columns)
    incumbent = panels[FINAL].p
    np.testing.assert_array_equal(p[:, outside], incumbent[:, outside])
    modified = np.abs(p - incumbent) > 1e-7
    check["formal"] = {"file": path.name, "sha256": digest(path), "R70_origin": 1728, "scored": False,
                       "modified_points": int(modified.sum()), "modified_grids": int(modified.any(axis=0).sum()),
                       "unchanged_outside_panel": len(outside)}
    report_path.write_text(json.dumps(check, indent=2), encoding="utf-8")
    print(check["formal"])


if __name__ == "__main__":
    main()
