"""Fit core-error gates with a per-window 1% guard on the other metrics."""

import hashlib
import json
import sys
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from peak_experts import HERE, NIGHT, build_snapshots
from walkforward import (
    FOLDS, R70, METRICS, gate, parts, from_parts, read_frame, read_inputs,
    previous_predictions, special_blocks, training_forecasts, weekday_block, overlay, predict,
    certificate,
)
from tune import Risk


OUTPUT = HERE / "results"
CORE_TARGET = np.array([120000., 550000.])
SECONDARY_CAP = 1.01
DEV = (861, 1150)
CHECK = 1439
FINAL = 1728


@dataclass
class RunWindow:
    key: int | str
    s: object
    previous: np.ndarray
    reference: np.ndarray | None


def numbers(y, p):
    return from_parts(*parts(y, p))


def score(window, p):
    old = numbers(window.s.truth, window.previous)
    values = numbers(window.s.truth, p)
    change = 100 * (values / old - 1)
    return {
        "previous": dict(zip(METRICS, old)), "candidate": dict(zip(METRICS, values)),
        "change_pct": dict(zip(METRICS, change)),
        "passes_secondary": bool(np.all(values[2:] <= old[2:] * SECONDARY_CAP)),
        "passes_targets": bool(np.all(values[:2] < CORE_TARGET)),
    }


def load_context():
    full, template, weekday, sunday = read_inputs()
    forward, week_only = training_forecasts(full, weekday)
    prior, refs = previous_predictions(full, weekday, sunday, template)
    previous = json.loads((NIGHT / "results/selected.json").read_text(encoding="utf-8"))
    snapshots = build_snapshots(full, template, weekday, sunday)
    with np.load(OUTPUT / "heads.npz") as heads:
        for (tag, origin), s in snapshots.items():
            for name in ("median_head", "mean_head"):
                s.bank[name] = heads[f"{tag}_{origin}_{name}"]
    sunday_block, formal = special_blocks(template, weekday, sunday, forward, week_only)
    windows = {}
    for origin in (*DEV, CHECK, FINAL):
        if origin == FINAL:
            block = formal
        else:
            block = weekday_block(str(origin), origin, full.index[origin],
                                  pd.Timestamp(full.index[origin]) + pd.Timedelta(minutes=5 * 289),
                                  full, weekday, forward)
        center = overlay(block, prior[origin], previous["recipe"], previous["restore_middle"],
                         previous["adapt_peak"], refs[origin])
        windows[origin] = RunWindow(origin, snapshots["fwd", origin], center, refs[origin])
    old_csv = NIGHT / "results/grid273_R70_NIGHT_PEAK_WALKFORWARD_1728.csv"
    if hashlib.sha256(old_csv.read_bytes()).hexdigest() != previous["formal_sha256"]:
        raise ValueError("Prior formal CSV changed")
    np.testing.assert_allclose(windows[FINAL].previous, read_frame(old_csv).to_numpy(float),
                               atol=1e-9, rtol=1e-14)
    sun_center = predict(sunday_block, previous["recipe"])
    windows["Sunday"] = RunWindow("Sunday", snapshots["wk", 1440], sun_center, None)
    return windows, snapshots, full, template, weekday


def shifted(p, offset):
    index = np.arange(len(p)) + offset
    return np.where(((index >= 0) & (index < len(p)))[:, None],
                    p[np.clip(index, 0, len(p) - 1)], p)


def expert_directions(window, late_bank=None, detailed=False, refine=False):
    anchor = window.s.anchor
    center = window.previous
    source = dict(window.s.bank)
    source.update({
        "rise12": 1.12 * center, "rise30": 1.30 * center, "drop12": .88 * center,
        "phase_15e": shifted(center, 3), "phase_15l": shifted(center, -3),
        "phase_30e": shifted(center, 6), "phase_30l": shifted(center, -6),
    })
    # In a previously flagged collapse, keep the current low prediction.
    risk = gate(center / np.maximum(anchor, 1.), .32, .68)
    low_band = (2e4, 1.7e5) if refine else (1.2e5, 4e5)
    flow = [gate(anchor, a, b) for a, b in (low_band, (7e5, 1.4e6), (2e6, 3.2e6), (5e6, 8e6))]
    bands = [*(a - b for a, b in zip(flow, flow[1:])), flow[-1]]
    h = window.s.index.hour.to_numpy()[:, None] + window.s.index.minute.to_numpy()[:, None] / 60
    evening = gate(h, 18, 21)
    variants = [
        ("peak", "consensus", "median_head", "toto", "tf", "tg", "ch", "drop12", "rise12"),
        ("peak", "consensus", "median_head", "mean_head", "toto", "tg", "ch", "drop12", "rise12"),
        ("peak", "clock_mean", "consensus", "consensus_upper", "median_head", "mean_head",
         "toto", "toto_tail", "times_tail", "ch", "tg", "drop12", "rise12", "rise30"),
        ("peak", "clock_mean", "consensus", "consensus_upper", "median_head", "mean_head",
         "toto_tail", "times_tail", "ch", "tg", "drop12", "rise12", "rise30"),
    ]
    if detailed:
        for i in (2, 3):
            variants[i] += ("phase_15e", "phase_15l", "phase_30e", "phase_30l")
    if late_bank:
        source.update(late_bank)
        for i in range(len(variants)):
            variants[i] += tuple(late_bank)
    names, groups, columns = [], [], []
    for i, (band, experts) in enumerate(zip(bands, variants)):
        if refine and i >= 1:
            morning = 1. - gate(h, 6, 9)
            night = gate(h, 20, 22)
            partitions = (("early", morning), ("day", 1 - morning - night), ("late", night))
        elif detailed and i >= 2:
            partitions = (("day", 1 - evening), ("late", evening))
        else:
            partitions = (("all", 1.),)
        for label, phase in partitions:
            start = len(columns)
            for name in experts:
                proposal = np.clip(source[name], .30 * center, 2.0 * center)
                if window.reference is not None:
                    proposal = np.minimum(proposal, 2. * window.reference)
                columns.append((risk * band * phase * (proposal - center)).astype(np.float32))
                names.append(f"{i}:{label}:{name}")
            groups.append(slice(start, len(columns)))
    return np.stack(columns, axis=-1), names, groups


def solve(windows, design, fit_keys, core_bias, cap, penalize, rmse_limit=None):
    _, names, groups = design[fit_keys[0]]
    risks = {key: Risk(windows[key].previous, windows[key].s.truth, design[key][0]) for key in fit_keys}
    penalty = np.array([1. if ":rise" in name or ":phase" in name else .6 for name in names])
    core_weights = np.asarray(core_bias)
    matrix = np.zeros((len(groups), len(names)))
    for row, group in zip(matrix, groups):
        row[group] = 1.

    def objective(w):
        values, derivatives = map(np.array, zip(*(risk.evaluate(w) for risk in risks.values())))
        return (float(np.mean(values[:, :2] @ core_weights) + penalize * ((w * w) @ penalty)),
                (core_weights @ derivatives[:, :2, :]).mean(axis=0) + 2 * penalize * w * penalty)

    def guard(w):
        # Leave numerical headroom for the exact float64 re-score.
        return np.concatenate([SECONDARY_CAP - 0.00001 - risk.evaluate(w)[0][2:] for risk in risks.values()])

    def guard_jac(w):
        return -np.concatenate([risk.evaluate(w)[1][2:] for risk in risks.values()])

    constraints = [
        {"type": "ineq", "fun": lambda w: cap - matrix @ w, "jac": lambda _: -matrix},
        {"type": "ineq", "fun": guard, "jac": guard_jac},
    ]
    if rmse_limit is not None:
        constraints.append({
            "type": "ineq",
            "fun": lambda w: np.array([rmse_limit / risk.baseline[1] - risk.evaluate(w)[0][1]
                                        for risk in risks.values()]),
            "jac": lambda w: -np.stack([risk.evaluate(w)[1][1] for risk in risks.values()]),
        })
    return minimize(objective, np.zeros(len(names)), method="SLSQP", jac=True,
                    bounds=[(0., cap)] * len(names), constraints=constraints,
                    options={"maxiter": 155, "ftol": 2e-8})


def candidate(window, design, weights):
    return np.maximum(window.previous + design[0] @ weights, 0.)


def replay_late(full, template):
    """Two-origin control. The project has no matched 861/1150 R80 inputs."""
    sys.path.insert(0, str(R70.parent / "portal_routes_20261031"))
    from round80_grid273_eight_phase import build_r80_eight_phase, build_r79_harmonic_5phase
    o = 1439
    with np.load(R70 / "r78_grid273_fast_cache.npz") as fast:
        r77 = fast["r77_1439"]
    with np.load(R70 / "r75_dev_cache.npz") as cached:
        params = [cached[f"fwd_{k}_1439"] for k in ("qc", "ps", "p4", "p5")]
    timestamps = full.index.to_series().iloc[o:o+289].reset_index(drop=True)
    past = full.iloc[:o].to_numpy(float)
    r79 = build_r79_harmonic_5phase(past, o, timestamps, r77, *params)["r79_harmonic_5phase_q90_protected"]
    r80 = build_r80_eight_phase(past, o, timestamps, r77, r79, *params)
    final_folder = HERE.parent.parent / "submissions"
    names = {
        "r80_mae": "grid273_R80_EIGHT_PHASE_ULTRA_MAE_RMSE.csv",
        "r80_rel": "grid273_R80_EIGHT_PHASE_ULTRA_RELATIVE.csv",
    }
    replay = {}
    for name, file in names.items():
        data = read_frame(final_folder / file)
        if not data.index.equals(template.index) or not data.columns.equals(template.columns):
            raise ValueError(f"Formal R80 identity failed for {file}")
        replay[name] = data.to_numpy(float)
    return {
        CHECK: {"r80_mae": r80["r80_eight_phase_ultra_mae_rmse"],
                "r80_rel": r80["r80_eight_phase_ultra_relative"]},
        FINAL: replay,
    }


def specialist_bank(windows, full):
    """The R17/R24 forecasts start 2–3 steps later than the early R70 caches."""
    root = R70.parent
    r17 = root / "round17_specialists_20261103"
    files = {
        "r17_l1": r17 / "specialist_gate/mae_fixed_neural",
        "r17_l2": r17 / "specialist_gate/rmse_fixed_neural_tailmean",
        "r17_chmae": r17 / "champions/mae",
        "r24_l12": root / "round24_dual_20261103/runs/adaptive_scale1_l20.005",
        "r19": root / "round19_active_20261103/delivery",
    }
    controls, banks = {}, {}
    for key, origin in ((861, 864), (1150, 1152), (1439, 1439), (1728, 1728)):
        w = windows[key]
        offset = origin - key
        if offset and pd.Timestamp(full.index[origin]) != w.s.index[offset]:
            raise ValueError("Specialist timestamp mismatch")
        s = w.s
        view = replace(s, index=s.index[offset:], anchor=s.anchor[offset:],
                       truth=None if s.truth is None else s.truth[offset:],
                       bank={name: array[offset:] for name, array in s.bank.items()})
        controls[key] = RunWindow(key, view, w.previous[offset:], w.reference[offset:])
        banks[key] = {name: np.load(folder / f"prediction_{origin}.npy")[:len(view.index)]
                      for name, folder in files.items()}
    return controls, banks


def run_family(windows, design, fit_keys, configs, assessment):
    results = []
    for label, core_weights, cap, regularization, *limit in configs:
        result = solve(windows, design, fit_keys, core_weights, cap, regularization, *limit)
        coeff = result.x
        observed = {key: score(windows[key], candidate(windows[key], design[key], coeff)) for key in assessment}
        proof = certificate(candidate(windows[FINAL], design[FINAL], coeff), windows[FINAL].reference)
        entry = {
            "name": label, "fit_windows": fit_keys, "scores": observed, "conditional_MAPE_bound": proof,
            "optimizer_converged": bool(result.success), "message": str(result.message),
            "iterations": int(result.nit), "coefficients": dict(zip(design[FINAL][1], coeff)),
        }
        results.append(entry)
        print(label, result.success, [(key, round(row["candidate"]["MAE"], 1),
            round(row["candidate"]["RMSE"], 1), row["passes_secondary"]) for key, row in observed.items()], flush=True)
    return results


def main():
    windows, snapshots, full, template, _ = load_context()
    configs = (
        ("MAE_balanced", (.65, .35), .70, .0005),
        ("RMSE_balanced", (.40, .60), .85, .0004),
        ("MAE_priority", (.85, .15), 1., .0001),
        ("RMSE_priority", (.25, .75), 1., .0001),
    )
    designs = {key: expert_directions(w, detailed=True) for key, w in windows.items()}
    trials = run_family(windows, designs, DEV, configs, (*DEV, CHECK, "Sunday"))
    late = replay_late(full, template)
    late_designs = {key: expert_directions(windows[key], bank, detailed=True) for key, bank in late.items()}
    late_trials = run_family(windows, late_designs, (CHECK,), configs, (CHECK,))
    controls = {key: score(windows[key], windows[key].previous) for key in (*DEV, CHECK, "Sunday")}
    r80_control = {name: score(windows[CHECK], prediction) for name, prediction in late[CHECK].items()}
    common_windows, specialists = specialist_bank(windows, full)
    specialists_design = {key: expert_directions(w, specialists[key], detailed=True)
                          for key, w in common_windows.items()}
    specialist_trials = run_family(common_windows, specialists_design, DEV,
                                   configs[:3], (*DEV, CHECK))
    refined = {
        key: expert_directions(windows[key], {**specialists[key], **late[key]}, detailed=True, refine=True)
        for key in (CHECK, FINAL)
    }
    refined_trials = run_family(windows, refined, (CHECK,), (
        ("refined_balanced", (.65, .35), .90, .00025),
        ("refined_MAE_constrained", (1., 0.), 1., .000035, 549975.),
        ("refined_MAE_priority", (.88, .12), 1., .000075),
    ), (CHECK,))
    report = {"targets": dict(zip(METRICS[:2], CORE_TARGET)), "secondary_cap": SECONDARY_CAP,
              "baseline": controls, "frozen_forward": trials,
              "retrospective_r80_control": r80_control, "retrospective_1439": late_trials,
              "frozen_forward_specialists": specialist_trials,
              "retrospective_refined_1439": refined_trials}
    (OUTPUT / "gate_search.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
