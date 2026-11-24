"""Tune the four priority errors with an unchanged-score MAPE certificate."""

import hashlib
import json

import numpy as np

from tune import (
    HERE, METRICS, R70, WEIGHTS, Risk, band_weights, build_bank, fit, metrics, read_frame, read_inputs,
)


V12_PATH = HERE / "inputs" / "grid273_R70_R8_BUDGET_FUSION_V12.csv"
V12_SHA = "e90a1559256c2f50e3aa20d201679b7056cd142414bcdc5bbaa03d4d230ebd46"
V12_OFFICIAL_MAPE = 175.8204
R70_OFFICIAL_MAPE = 580.2534
DEV = (861, 1150)
CHECK = 1439
FINAL = 1728
ORIGINS = (*DEV, CHECK, FINAL)
FOUR_WEIGHTS = np.array([.30, .30, 0., .15, .15])


def score(y, forecast, r70):
    base, actual = metrics(y, r70), metrics(y, forecast)
    gain = 100 * (1 - actual / base)
    return {
        "R70": dict(zip(METRICS, base)),
        "candidate": dict(zip(METRICS, actual)),
        "gain_pct": dict(zip(METRICS, gain)),
        "weighted_gain_pct": float(WEIGHTS @ gain),
        "four_metric_contribution_pct": float(FOUR_WEIGHTS @ gain),
    }


def build_directions(anchor, variants, own, budget, upper_budget, focused, use_crash, mask_prior):
    r70 = variants["R70"]
    low_bound = np.maximum(0., (1. - budget) * anchor)
    high_bound = (1. + upper_budget) * anchor
    historical = {
        name: r70 + own[2][:, :, index]
        for index, name in enumerate(own[4])
        if name in ("2:clock", "3:crest", "4:peak", "4:toto1b", "4:chronos", "4:timesfm")
    }
    names, columns, groups = [], [], []
    choices = [
        ("V5", "R8", "V3"),
        ("V5", "R8", "V3", "R70", "V12_low"),
        ("R70", "V2", "V3", "V4", "V5", "GPU1", "2:clock", "raise", "lower"),
        ("R70", "V2", "V3", "GPU1", "3:crest", "raise", "lower"),
        ("R70", "GPU1", "4:peak", "4:toto1b", "4:chronos", "4:timesfm", "raise", "lower"),
    ]
    proposals = {
        **variants, **historical,
        "V12_low": .60 * anchor + .40 * variants["R8"],
        "raise": 1.12 * anchor, "lower": .88 * anchor,
    }
    if use_crash:
        r8 = variants["R8"]
        relative = r8 / np.maximum(r70, 1.)
        peak_protection = 1. / (1. + (r70 / 2e6) ** 4)
        crash_names = []
        for cutoff in (.03, .12, .35):
            name = f"crash_{cutoff}"
            gate = peak_protection * np.clip((cutoff - relative) / (.8 * cutoff), 0., 1.)
            proposals[name] = anchor + gate * np.minimum(r8 - anchor, 0.)
            crash_names.append(name)
        for cutoff in (30., 200., 1000.):
            name = f"tiny_{int(cutoff)}"
            gate = peak_protection * np.clip((cutoff - r8) / (.8 * cutoff), 0., 1.)
            proposals[name] = anchor + gate * np.minimum(r8 - anchor, 0.)
            crash_names.append(name)
        for band in range(1, 5):
            choices[band] += tuple(crash_names)
    if mask_prior:
        proposals.update(mask_prior)
        for band in (2, 3):
            choices[band] += tuple(mask_prior)
    for band, (gate, options) in enumerate(zip(band_weights(r70), choices)):
        first = len(names)
        for name in options:
            if focused and band < 2:
                continue
            delta = gate * (np.clip(proposals[name], low_bound, high_bound) - anchor)
            names.append(f"{band}:{name}")
            columns.append(delta.astype(np.float32))
        if len(names) > first:
            groups.append(slice(first, len(names)))
    return np.stack(columns, axis=-1), names, groups


def certificate(forecast, reference):
    change = forecast - reference
    if np.any((reference == 0) & (change != 0)):
        raise ValueError("The MAPE certificate requires fixed zero anchors")
    ratio = np.divide(change, reference, out=np.zeros_like(change), where=reference > 0)
    up = max(0., float(ratio.max()))
    down = max(0., float(-ratio.min()))
    # For y>0, an increase d<=up*q adds at most up*(|q-y|/y+1).
    # A decrease d<=down*q can only increase the loss by at most down.
    bound = (1 + up) * (V12_OFFICIAL_MAPE + .00005) + 100 * max(up, down)
    return {
        "max_upward_fraction": up,
        "max_downward_fraction": down,
        "MAPE_upper_bound": bound,
        "R70_MAPE_lower_bound": R70_OFFICIAL_MAPE - .00005,
        "passes": bool(bound <= R70_OFFICIAL_MAPE - .00005),
        "conditions": "Verified scored V12 CSV, unchanged target set, nonnegative traffic, same MAPE scorer.",
    }


def main():
    train, template, weekday, sunday = read_inputs()
    if hashlib.sha256(V12_PATH.read_bytes()).hexdigest() != V12_SHA:
        raise ValueError("V12 official CSV identity failed")
    v12 = read_frame(V12_PATH)
    if not v12.index.equals(template.index) or not v12.columns.equals(template.columns):
        raise ValueError("V12 formal test index or columns changed")
    source = np.load(HERE / "teammate_aligned.npz")
    inputs = train.to_numpy(float), weekday.to_numpy(float), sunday.to_numpy(float)
    own = {origin: build_bank(origin, *inputs) for origin in ORIGINS}
    banks = {}
    for origin in ORIGINS:
        banks[origin] = {name: source[f"{origin}_{name}"]
                         for name in ("R70", "GPU1", "V2", "V3", "V4", "V5", "R8", "V12")}
        np.testing.assert_allclose(banks[origin]["R70"], own[origin][0], atol=1e-7, rtol=0)
    np.testing.assert_allclose(banks[FINAL]["V12"], v12.to_numpy(float), atol=1e-7, rtol=0)
    banks[FINAL]["V12"] = v12.to_numpy(float)
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    experiments = (
        ("four_errors_15", .15, .15, True, FOUR_WEIGHTS, None, False, False, None),
        ("four_errors_35", .35, .35, True, FOUR_WEIGHTS, None, False, False, None),
        ("four_errors_60", .60, .60, True, FOUR_WEIGHTS, None, False, False, None),
        ("weighted_35", .35, .35, False, WEIGHTS, None, False, False, None),
        ("weighted_60", .60, .60, False, WEIGHTS, None, False, False, None),
        ("four_errors_target", .60, .60, False, FOUR_WEIGHTS, .05, False, False, None),
        ("crash_weighted", .99, .35, False, WEIGHTS, None, True, False, None),
        ("crash_four_errors", .99, .35, False, FOUR_WEIGHTS, .05, True, False, None),
        ("crash_with_6pct_dev", .99, .35, False, FOUR_WEIGHTS, .06, True, False, None),
        ("crash_mask_specialists", .99, .35, False, FOUR_WEIGHTS, .05, True, True, None),
        ("crash_mask_balanced", .99, .35, False, FOUR_WEIGHTS, .05, True, True, .003),
        ("crash_mask_balanced_6pct", .99, .35, False, FOUR_WEIGHTS, .06, True, True, .003),
    )
    with np.load(R70 / "empirical_fwd_cache.npz") as empirical:
        mask_priors = {
            origin: {name: empirical[f"{origin}_{name}"] for name in ("masked1e4", "masked1e5")}
            for origin in ORIGINS
        }
    records = []
    eligible = []
    for name, down, up, focused, weights, target, use_crash, use_masks, temperature in experiments:
        directions = {
            origin: build_directions(bank["V12"], bank, own[origin], down, up, focused,
                                     use_crash, mask_priors[origin] if use_masks else {})
            for origin, bank in banks.items()
        }
        _, names, groups = directions[861]
        risks = {
            origin: Risk(banks[origin]["V12"], own[origin][1], directions[origin][0],
                         reference=banks[origin]["R70"])
            for origin in DEV
        }
        result = fit(risks, names, groups, DEV, DEV, .85, .0008, guard_metrics=(2,),
                     objective_weights=weights, target=target, balance_temperature=temperature)
        def predict(origin):
            return np.maximum(banks[origin]["V12"] + directions[origin][0] @ result.x, 0.)

        observed = {
            str(origin): score(own[origin][1], predict(origin), banks[origin]["R70"])
            for origin in (*DEV, CHECK)
        }
        formal = predict(FINAL)
        proof = certificate(formal, banks[FINAL]["V12"])
        row = {
            "name": name, "optimizer_converged": bool(result.success),
            "optimizer_message": result.message, "iterations": result.nit,
            "recipe": {"down": down, "up": up, "focused": focused,
                       "use_crash": use_crash, "use_mask_prior": use_masks},
            "scores": observed, "certificate": proof,
            "coefficients": dict(zip(names, result.x)),
        }
        records.append(row)
        print(name, result.success, [
            (key, round(value["weighted_gain_pct"], 3), round(value["four_metric_contribution_pct"], 3),
             round(value["gain_pct"]["MAPE"], 3))
            for key, value in observed.items()
        ], "MAPE <=", round(proof["MAPE_upper_bound"], 3), flush=True)
        if (result.success and proof["passes"] and
                all(s["gain_pct"]["MAPE"] >= 0 for s in observed.values())):
            eligible.append((row, formal))
    # Prefer a recipe reaching the weighted target, then the four priority errors.
    if eligible:
        def rank(item):
            scores = item[0]["scores"]
            return (
                all(s["weighted_gain_pct"] >= 5. for s in scores.values()),
                scores[str(CHECK)]["four_metric_contribution_pct"],
                min(s["four_metric_contribution_pct"] for s in scores.values()),
            )

        chosen, prediction = max(eligible, key=rank)
        frame = template.copy()
        frame.iloc[:, :] = prediction
        path = output / "grid273_R70_WEIGHTED_MAPE_GUARDED_1728.csv"
        frame.to_csv(path, float_format="%.12f")
        reread = read_frame(path)
        if not reread.index.equals(template.index) or not reread.columns.equals(template.columns):
            raise ValueError("Exported test index changed")
        np.testing.assert_allclose(reread.to_numpy(), prediction, rtol=1e-14, atol=1e-10)
        chosen["certificate"] = certificate(reread.to_numpy(float), banks[FINAL]["V12"])
        if not chosen["certificate"]["passes"]:
            raise ValueError("Exported forecast failed the MAPE certificate")
        chosen["formal_csv"] = path.name
        chosen["formal_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        chosen = None
    report = {"fit_windows": DEV, "check_window": CHECK, "formal_origin": FINAL,
              "weights": dict(zip(METRICS, WEIGHTS)), "trials": records, "selected": chosen,
              "sunday_exact_team_replay_available": False}
    (output / "targeted_search.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
