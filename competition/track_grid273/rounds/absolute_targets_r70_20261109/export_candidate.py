"""Replay the frozen 1439-selected candidate and write the 1728 CSV."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd

from gated_fusion import (
    CHECK, CORE_TARGET, FINAL, OUTPUT, SECONDARY_CAP, candidate, certificate,
    expert_directions, gate, load_context, numbers, replay_late, score,
    solve, specialist_bank, RunWindow,
)
from walkforward import FOLDS, R70, METRICS, parts, from_parts, read_frame


def six_fold_heads(snapshots, full):
    totals = {name: np.zeros(5) for name in ("R70", "median_head", "mean_head")}
    counts = np.zeros(5)
    timeline = pd.to_datetime(full.index)
    observed_rows = []
    for _, origin, start, stop in FOLDS:
        rows = np.flatnonzero((timeline >= pd.Timestamp(start)) & (timeline < pd.Timestamp(stop)))
        observed_rows.extend(rows.tolist())
        s = snapshots["fwd", origin]
        offset = rows - origin
        if offset.min() < 0 or offset.max() >= len(s.index):
            raise ValueError("Six-fold forecast mismatch")
        y, r70 = s.truth[offset], s.anchor[offset]
        sums, n = parts(y, r70)
        totals["R70"] += sums
        counts += n
        for name in ("median_head", "mean_head"):
            prediction = r70 + .55 * gate(r70, 3e5, 1.5e6) * (s.bank[name][offset] - r70)
            totals[name] += parts(y, prediction)[0]
    if len(observed_rows) != 1150 or len(set(observed_rows)) != 1150:
        raise ValueError("Original six-fold coverage changed")
    return {name: dict(zip(METRICS, from_parts(sums, counts))) for name, sums in totals.items()}


def grid_group_check(w, design, columns):
    mapping = pd.read_csv(R70.parent / "portal_routes_20261031/data/grid273/grid_cell_membership.csv")
    cells = mapping.set_index("grid_id").loc[columns, "cell_id"]
    codes = pd.Categorical(cells).codes
    labels = codes % 3
    combined = w.previous.copy()
    details = []
    rmse_ratio = 549975. / numbers(w.s.truth, w.previous)[1]
    for fold in range(3):
        train, test = labels != fold, labels == fold
        source = replace(w.s, truth=w.s.truth[:, train], anchor=w.s.anchor[:, train])
        fit_window = RunWindow(CHECK, source, w.previous[:, train], w.reference[:, train])
        fit_design = (design[0][:, train], *design[1:])
        result = solve({CHECK: fit_window}, {CHECK: fit_design}, (CHECK,), (1., 0.), 1., .000035,
                       rmse_ratio * numbers(source.truth, fit_window.previous)[1])
        combined[:, test] = np.maximum(w.previous[:, test] + design[0][:, test] @ result.x, 0.)
        details.append({"fold": fold, "grids": int(test.sum()), "optimizer_converged": bool(result.success)})
    return {"scope": "Same 1439 timestamps, three parent-cell groups left out in turn",
            "scores": score(w, combined), "folds": details}


def main():
    results = json.loads((OUTPUT / "gate_search.json").read_text(encoding="utf-8"))
    eligible = [entry for entry in results["retrospective_refined_1439"]
                if entry["optimizer_converged"] and entry["scores"][str(CHECK)]["passes_targets"]
                and entry["scores"][str(CHECK)]["passes_secondary"] and entry["conditional_MAPE_bound"]["passes"]]
    if not eligible:
        raise ValueError("No retrospective candidate passed the requested thresholds")
    picked = min(eligible, key=lambda row: row["scores"][str(CHECK)]["candidate"]["MAE"])
    windows, snapshots, full, template, _ = load_context()
    late = replay_late(full, template)
    _, specialists = specialist_bank(windows, full)
    design = {
        key: expert_directions(windows[key], {**specialists[key], **late[key]}, detailed=True, refine=True)
        for key in (CHECK, FINAL)
    }
    coeff = np.array([picked["coefficients"][name] for name in design[FINAL][1]])
    for group in design[FINAL][2]:
        if coeff[group].sum() > 1 + 1e-9 or np.any(coeff[group] < 0):
            raise ValueError("Frozen direction weights are outside the convex group")
    replay = candidate(windows[CHECK], design[CHECK], coeff)
    confirmed = score(windows[CHECK], replay)
    np.testing.assert_allclose(list(confirmed["candidate"].values()),
                               list(picked["scores"][str(CHECK)]["candidate"].values()), rtol=1e-12)
    if not confirmed["passes_targets"] or not confirmed["passes_secondary"]:
        raise ValueError("Frozen 1439 replay no longer passes")
    final = candidate(windows[FINAL], design[FINAL], coeff)
    path = OUTPUT / "grid273_ABSOLUTE_TARGETS_RESEARCH_1728.csv"
    pd.DataFrame(final, index=template.index, columns=template.columns).to_csv(path, float_format="%.12f")
    checked = read_frame(path)
    if checked.shape != (289, 273) or not checked.index.equals(template.index) or not checked.columns.equals(template.columns):
        raise ValueError("Formal forecast format changed")
    np.testing.assert_allclose(checked.to_numpy(), final, rtol=1e-14, atol=1e-9)
    if not np.isfinite(checked.to_numpy()).all() or (checked.to_numpy() < 0).any():
        raise ValueError("Formal forecast contains invalid traffic")
    proof = certificate(checked.to_numpy(), windows[FINAL].reference)
    if not proof["passes"]:
        raise ValueError("Formal MAPE certificate failed")
    audit = {
        "selected": picked["name"], "fit_and_selection": CHECK,
        "targets": dict(zip(METRICS[:2], CORE_TARGET)), "secondary_max_relative_increase": SECONDARY_CAP - 1,
        "confirmed_1439": confirmed, "same_time_grid_group_check": grid_group_check(windows[CHECK], design[CHECK], template.columns),
        "six_fold_standalone_heads": six_fold_heads(snapshots, full),
        "official": {"origin": FINAL, "scored": False, "csv": path.name,
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "conditional_MAPE_vs_R70": proof},
    }
    (OUTPUT / "selected.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
