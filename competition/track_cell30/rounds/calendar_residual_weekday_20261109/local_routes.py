"""Select disjoint low and mid/high corrections with per-cell stability checks."""

import numpy as np


def split_basis(w, experts, gate):
    p = w.incumbent
    lower = 1 - gate(p, 2e5, 8e5)
    upper = gate(p, 8e5, 1.35e6)
    night = (w.snapshot["phase"] == 7)[:, None]
    extras = {"scale": .45 * p, "peak_scale": .45 * p * gate(p, 1.4e6, 3e6),
              "night_scale": .45 * p * night}
    low = {name: lower * d for name, d in (experts | extras).items() if name not in ("peak_scale", "night_scale")}
    high = {name: upper * d for name, d in (experts | extras).items() if not name.startswith("low_")}
    return {"low": low, "main": high}


def predict(w, groups, rules):
    p = w.incumbent.copy()
    for mode, changes in rules.items():
        for index, rule in changes.items():
            col = int(index)
            p[:, col] += rule["weight"] * groups[mode][rule["expert"]][:, col]
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid routed forecast")
    return p


def changes_for(windows, groups, per_cell, strict):
    data = []
    for w in windows.values():
        y = w.truth
        p = w.incumbent[:len(y)]
        night = (w.snapshot["phase"][:len(y)] == 7)[:, None]
        steps = np.arange(len(y))
        variations = (y, .94 * y, 1.06 * y, y * (1 - .16 * night),
                      y[np.minimum(steps + 3, len(y) - 1)], y[np.maximum(steps - 3, 0)])
        data.append((p, variations, np.array([per_cell(z, p) for z in variations])))

    fitted = {}
    for group in ("low", "main"):
        earlier = next(iter(groups.values()))[group]
        directions = []
        gain = []
        for key in earlier:
            for magnitude in ((.06, .14, .28) if group == "low" else (.04, .10, .20)):
                for weight in (-magnitude, magnitude):
                    directions.append((key, weight))
                    predictions = [p + weight * candidates[group][key][:len(p)]
                                   for (p, _, _), candidates in zip(data, groups.values())]
                    gain.append([1 - np.array([per_cell(y, prediction) for y in variations]) / old
                                 for prediction, (_, variations, old) in zip(predictions, data)])
        gains = np.asarray(gain)
        nominal, stressed = gains[:, :, 0], gains[:, :, 1:]
        utility = np.array([.15, .10, .55, .10, .10] if group == "low" else [.26, .43, .03, .14, .14])
        nominal_gain = nominal @ utility
        stress_min = (stressed @ utility).min(axis=(1, 2))
        stress_rate = (stressed >= -1e-12).mean(axis=(1, 2, 4))
        fit_score = .70 * nominal_gain[:, 1:].min(axis=1) + .30 * nominal_gain[:, 1:].mean(axis=1)
        candidate = (nominal >= -1e-12).all(axis=(1, 3))
        candidate &= (stress_min >= (-.0015 if strict else -.004)) & (stress_rate >= (.72 if strict else .63))
        score = fit_score + (.95 if strict else .45) * stress_min
        score = np.where(candidate & (score > 0), score, -np.inf)
        fitted[group] = {str(col): {"expert": directions[k][0], "weight": directions[k][1]}
                         for col, k in enumerate(score.argmax(axis=0)) if np.isfinite(score[k, col])}
    return fitted
