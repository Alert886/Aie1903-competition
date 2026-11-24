"""Compare Cell30 forecasts and fit weekday-only affine corrections."""

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE.parent / "eight_phase_sealed_20261109"
SHARED = ROOT / "track_grid273/rounds/eight_phase_sealed_20261109"
sys.path.insert(0, str(SHARED))
import segment_experiment as phase


TRACK = phase.CELL30
METRICS = TRACK.metrics
ORIGINS = tuple(phase.ALIGNED_CELL30)
DEV = ORIGINS[:2]
CHECK = ORIGINS[-1]
FINAL = phase.FINAL
RESULTS = HERE / "results"
ARMS = (("convex", False, False), ("signed", True, False), ("gated_signed", True, True))
ROBUST_ARMS = (("robust_core", True, "robust_core"), ("robust_peak", True, "robust_peak"))
HISTORY_ARMS = (("history", True, "history"),)
CONFIDENCE_ARMS = (("consensus", False, "consensus"), ("strict_consensus", False, "strict_consensus"))
EARLY = 288
PREVIOUS_SOURCE = "https://github.com/Alert886/Aie1903-competition/tree/32338c8049c4bad18c5e9ef7eeb4c6e5d33ddc35/competition/track_cell30/rounds/eight_phase_sealed_20261109"
SECOND_SOURCE = "https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-second-guarded-official-20261108"


@dataclass
class Window:
    origin: int
    incumbent: np.ndarray
    truth: np.ndarray | None
    snapshot: dict
    heads: dict
    quantiles: dict
    history: np.ndarray


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def scores(y, p):
    return phase.metrics(y, p, TRACK)


def keyed(values):
    return dict(zip(METRICS, (float(value) for value in values)))


def label(origin):
    return str(phase.ALIGNED_CELL30.get(origin, "early_weekday_288"))


def change(y, old, new):
    a, b = scores(y, old), scores(y, new)
    relative = 100 * (b / a - 1)
    return {"old": keyed(a), "new": keyed(b), "error_change_pct": keyed(relative),
            "passes": bool(np.all(relative[:2] < -1e-7) and np.all(relative[2:] <= 1e-10))}


def load_windows(origins, with_bank=False):
    train, template, manifest = phase.read_inputs(
        ROOT / "round41_cell30_sunday_holdout_20261103/weekday_train.csv",
        ROOT / "portal_routes_20261031/data/cell30/cell_30_test.csv",
        PREVIOUS / "inputs/weekday_bank.npz", TRACK,
    )
    results = PREVIOUS / "results"
    selected = read_json(results / "selection.json")
    repair = read_json(results / "mask_selection.json")
    evaluation = read_json(results / "evaluation.json")
    if (selected["bank_sha256"] != manifest["bank_sha256"]
            or phase.digest(results / "selection.json") != evaluation["selection_sha256"]
            or phase.digest(results / "mask_selection.json") != evaluation["mask_selection_sha256"]):
        raise ValueError("Existing Cell30 baseline identity changed")
    if evaluation["selected_arm_before_friday"] != "mask_repair":
        raise ValueError("Unexpected existing Cell30 prediction method")
    cfg = repair["selected"]
    snapshot_origins = sorted(set(origins) | {o for o in phase.ORIGINS if o < max(origins)})
    with np.load(PREVIOUS / "inputs/weekday_bank.npz", allow_pickle=False) as bank:
        snapshots = {o: phase.snapshot(bank, train, o, TRACK) for o in snapshot_origins}
        quantiles = {o: {
            name: bank[f"{o}_{name}"].astype(float) for name in (
                "chronos_raw", "chronos_log", "times_raw", "times_asinh",
                "toto_raw", "toto_asinh", "toto_log")
        } for o in origins} if with_bank else {}
    windows = {}
    for o in origins:
        heads = phase.fit_predict(snapshots, train, o, TRACK)[0]
        prev = phase.repaired_forecast(phase.masked_directions(
            snapshots[o], heads[repair["parent"]], repair["core"], cfg["trust"], cfg["clock_mix"], TRACK
        ), cfg["strength"])
        stop = DEV[0] if o == EARLY else o + 289
        y = None if o == FINAL else train.iloc[o:stop].to_numpy(float)
        if o == FINAL:
            path = results / evaluation["formal"]["file"]
            if phase.digest(path) != evaluation["formal"]["sha256"]:
                raise ValueError("Existing formal file changed")
            np.testing.assert_allclose(prev, pd.read_csv(path, index_col=0).to_numpy(float),
                                       rtol=1e-14, atol=1e-9)
        elif o != EARLY:
            recorded = evaluation["aligned_original_origins"][str(phase.ALIGNED_CELL30[o])]
            np.testing.assert_allclose(scores(y, prev), [recorded[k] for k in METRICS], rtol=1e-12)
        windows[o] = Window(o, prev, y, snapshots[o], heads, quantiles.get(o, {}),
                            train.iloc[:o].to_numpy(float))
    return windows, template


def reference_predictions():
    registry = {
        "R65": ("round65_cell30_seven_family_grand_pareto_20261104", "causal_selected"),
        "R81": ("round81_cell30_eight_phase_harmonic_bayes_20261104", "c30_r81_eight_phase_ultra_mae_rmse"),
        "R83": ("round83_cell30_sunday16h_upweighted_20261105", "c30_r83_sunday16h_peak_mae_rmse"),
    }
    return {label: {o: np.load(ROOT / directory / "predictions" /
                               str(phase.ALIGNED_CELL30[o]) / f"{file}.npy", allow_pickle=False)
                    for o in ORIGINS} for label, (directory, file) in registry.items()}


def diagnose():
    windows, _ = load_windows(ORIGINS)
    previous = np.concatenate([w.incumbent for w in windows.values()])
    truth = np.concatenate([w.truth for w in windows.values()])
    clocks = np.concatenate([w.snapshot["phase"] for w in windows.values()])
    known = read_json(PREVIOUS / "results/github_comparison.json")["historical_aligned"]["references"]
    names = {"R65": "R65 causal selected", "R81": "R81 ultra MAE/RMSE", "R83": "R83 peak MAE/RMSE"}
    result = {}
    for label, refs in reference_predictions().items():
        p = np.concatenate([refs[o] for o in ORIGINS])
        archived = known[names[label]]
        np.testing.assert_allclose(scores(truth, p), [archived["metrics"][k] for k in METRICS], rtol=1e-12)
        abs_delta = np.abs(previous - truth) - np.abs(p - truth)
        mse_delta = np.square(previous - truth) - np.square(p - truth)
        normalizer = scores(truth, p)[1] + scores(truth, previous)[1]

        def contribution(mask):
            return {"n": int(mask.sum()), "MAE_gap": float(abs_delta[mask].sum() / truth.size),
                    "RMSE_gap": float(mse_delta[mask].sum() / (truth.size * normalizer)),
                    "previous_mean_bias": float((previous[mask] - truth[mask]).mean()),
                    "reference_mean_bias": float((p[mask] - truth[mask]).mean())}

        phase_gap = {name: contribution(np.broadcast_to((clocks == i)[:, None], truth.shape))
                     for i, name in enumerate(phase.PHASES)}
        flow_gap = {f"{low:g}-{high:g}": contribution((truth >= low) & (truth < high))
                    for low, high in zip((0., 3e5, 1e6, 3e6), (3e5, 1e6, 3e6, np.inf))}
        per_window = {str(phase.ALIGNED_CELL30[o]): change(w.truth, refs[o], w.incumbent)
                      for o, w in windows.items()}
        result[label] = {"pooled": change(truth, p, previous), "windows": per_window,
                         "phase_gap": phase_gap, "true_flow_gap": flow_gap,
                         "source": archived["source"]}
    write_json(RESULTS / "diagnosis.json", result)
    for label, row in result.items():
        print(label, [(key, round(v["MAE_gap"]), round(v["RMSE_gap"])) for key, v in row["phase_gap"].items()])
        print(" true flow", [(key, round(v["MAE_gap"]), round(v["RMSE_gap"]),
                             round(v["previous_mean_bias"])) for key, v in row["true_flow_gap"].items()])
        print(" windows", [(key, round(v["error_change_pct"]["MAE"], 3),
                             round(v["error_change_pct"]["RMSE"], 3)) for key, v in row["windows"].items()])


def directions(w, gated):
    p, s, q = w.incumbent, w.snapshot, w.quantiles
    history_mean = s["x"][..., 2] * s["scale"]
    history_median = s["x"][..., 3] * s["scale"]
    names = {}

    def add(name, proposal, weight=1.):
        names[name] = weight * np.clip(proposal - p, -.40 * p, .55 * p)

    if gated in ("consensus", "strict_consensus"):
        strict = gated == "strict_consensus"
        slot = (w.origin + np.arange(len(p))) % 288
        days = np.arange((w.origin + 287) // 288)
        offsets = np.arange(-6, 7, 2)
        ix = 288 * days[:, None, None] + (slot[None, None, :] + offsets[None, :, None]) % 288
        temporal = (ix < w.origin) * np.exp(-abs(offsets)[None, :, None] / 6.)
        temporal = temporal.reshape(-1, len(p), 1)
        sample = w.history[np.minimum(ix, w.origin - 1)].reshape(-1, *p.shape)
        models = np.concatenate(list(q.values()), axis=0)
        recent = w.history[-288:].mean(axis=0)
        stabilized = np.maximum(sample, np.maximum(.04 * recent, 1.))
        model_scale = np.maximum(models, np.maximum(.04 * recent, 1.))
        high = phase.gate(p, 1e6, 2.3e6)
        night = (w.snapshot["phase"] == 7)[:, None]

        def confidence(values, weight, sign):
            preference = (sign * (values - p) > 0)
            return (weight * preference).sum(axis=0) / weight.sum(axis=0)

        for label_name, sign in (("up", 1), ("down", -1)):
            history_support = confidence(sample, temporal / stabilized, sign)
            model_support = confidence(models, 1. / model_scale, sign)
            support = np.minimum(history_support, model_support)
            gate = phase.gate(support, .56 if strict else .49, .74 if strict else .68)
            target = np.minimum(history_mean, models.mean(axis=0)) if sign > 0 else np.maximum(history_mean, models.mean(axis=0))
            delta = sign * np.maximum(sign * (target - p), 0.)
            add(f"{label_name}_consensus", p + delta, gate)
            add(f"{label_name}_scale", p * (1 + sign * .18), gate)
            add(f"{label_name}_high", p * (1 + sign * .22), gate * high)
            add(f"{label_name}_night", p * (1 + sign * .22), gate * night)
        return names

    add("weekday_core", s["base"])
    add("clock_mean", history_mean)
    add("clock_median", history_median)
    for name, quantiles in q.items():
        add(f"{name}_median", quantiles[4])
        add(f"{name}_mean", quantiles.mean(axis=0))
    for arm in ("shared", "phase", "shrink"):
        for head in ("median", "mean"):
            add(f"{arm}_{head}", w.heads[arm][head])

    if gated:
        gate = phase.gate
        low = 1 - gate(p, 2e5, 8e5)
        high = gate(p, 1e6, 3e6) * gate(s["p2"], .4, .85)
        mid = gate(p, 3e5, 7e5) * (1 - gate(p, 1.4e6, 3e6))
        night = np.mean([phase.phase_id((s["minutes"] + offset) % 1440) == 7
                         for offset in (-10, -5, 0, 5, 10)], axis=0)[:, None]
        low_quantile = np.median([a[2] for a in q.values()], axis=0)
        high_quantile = np.median([a[7] for a in q.values()], axis=0)
        add("low_robust_quantile", np.minimum(p, low_quantile), low)
        add("low_clock_mape", np.minimum(p, s["micro"]), low)
        add("mask1_median", .5 * (s["clock_mask1"] + w.heads["shared"]["mask1"]), mid)
        add("mask2_median", .5 * (s["clock_mask2"] + w.heads["shared"]["mask2"]), gate(p, 6e5, 1.7e6))
        add("high_upper_quantile", np.maximum(p, high_quantile), high)
        add("night_high_upper_quantile", np.maximum(p, high_quantile), night * high)
        add("night_high_clock", history_mean, night * high)
        add("night_high_local_mean", w.heads["shrink"]["mean"], night * high)

    if gated in ("robust_core", "robust_peak", "history"):
        lower = np.median([a[1] for a in q.values()], axis=0)
        upper = np.median([a[7] for a in q.values()], axis=0)
        prior_ratio = history_mean / np.maximum(p, 1.)
        low_risk = (1 - gate(p, 3e5, 1.2e6)) * gate(p / np.maximum(lower, 1.), 1.3, 2.3)
        low_clock = (1 - gate(p, 4e5, 1.8e6)) * gate(p / np.maximum(s["micro"], 1.), 1.15, 2.1)
        high_agree = gate(p, 9e5, 2.6e6) * gate(s["p2"], .45, .85) * gate(prior_ratio, .7, 1.05)
        add("low_uncertain", np.minimum(p, .6 * lower + .4 * history_median), low_risk)
        add("low_clock_risk", np.minimum(p, s["micro"]), low_clock)
        add("mask1_clock_only", s["clock_mask1"], mid)
        add("mask2_clock_only", s["clock_mask2"], gate(p, 6e5, 1.4e6))
        add("supported_high", np.maximum(p, np.minimum(upper, 1.25 * history_mean)), high_agree)
        add("high_consensus_mean", w.heads["shared"]["mean"], high_agree)
        if gated == "robust_peak":
            add("night_supported_high", np.maximum(p, np.minimum(upper, 1.25 * history_mean)), night * high_agree)
            add("night_peak_spread", p + np.maximum(upper - history_median, 0.), night * high_agree)
            for family in ("chronos_raw", "toto_raw", "times_asinh"):
                add(f"{family}_high_excess", q[family].mean(axis=0), high_agree)
        if gated == "history":
            slots = (w.origin + np.arange(len(p))) % 288
            last_full = w.history[(w.origin // 288 - 1) * 288:w.origin // 288 * 288]
            recent = gaussian_filter1d(last_full, sigma=2., axis=0, mode="wrap")[slots]
            wide = gaussian_filter1d(history_mean[:288], sigma=5., axis=0, mode="wrap")
            wide = wide[np.arange(len(p)) % 288]
            near = min(72, w.origin - 288)
            drift = np.ones(p.shape[1])
            if near:
                drift = np.clip((w.history[-near:].sum(axis=0) + 1.) /
                                (w.history[-near - 288:-288].sum(axis=0) + 1.), .8, 1.25)
            lead = np.exp(-np.arange(len(p)) / 190.)[:, None]
            recent_growth = 1 + (drift - 1) * lead
            add("recent_clock", recent)
            add("recent_clock_smooth", .5 * recent + .5 * wide)
            add("recent_drift", p * recent_growth)
            add("recent_high_drift", p * recent_growth, high_agree)
            add("stable_high_clock", np.maximum(p, recent), high_agree)
            add("night_recent_clock", recent, night)
            add("night_clock_peak", np.maximum(p, recent), night * high)
            add("night_bias", 1.20 * p, night * high)
    return names


class Loss:
    """Five losses relative to the incumbent, with analytic subgradients."""

    def __init__(self, window, columns):
        truth = window.truth.ravel()
        incumbent = window.incumbent[:len(window.truth)]
        self.residual = (incumbent - window.truth).ravel()
        self.columns = columns
        self.scale = scores(window.truth, incumbent)
        self.absolute_weights = np.zeros((4, truth.size))
        self.absolute_weights[0] = 1 / (truth.size * self.scale[0])
        for row, mask in enumerate((truth > 0, truth >= TRACK.mask1, truth >= TRACK.mask2), 1):
            self.absolute_weights[row, mask] = 100 / (mask.sum() * self.scale[row + 1] * truth[mask])
        self.cache = None

    def evaluate(self, weights):
        if self.cache is not None and np.array_equal(weights, self.cache[0]):
            return self.cache[1:]
        error = self.residual + self.columns @ weights
        rmse = np.sqrt(np.mean(error ** 2))
        losses = np.insert(self.absolute_weights @ np.abs(error), 1, rmse / self.scale[1]) - 1.
        gradient = np.insert((self.absolute_weights * np.sign(error)) @ self.columns, 1,
                             error @ self.columns / (error.size * rmse * self.scale[1]), axis=0)
        self.cache = weights.copy(), losses, gradient
        return losses, gradient


def fit_arm(windows, signed, gated, robust=False):
    bases = [directions(w, gated) for w in windows]
    names = list(bases[0])
    n = len(names)
    losses = []
    for w, basis in zip(windows, bases):
        matrix = np.column_stack([column[:len(w.truth)].ravel() for column in basis.values()])
        if signed:
            matrix = np.column_stack((matrix, -matrix))
        losses.append(Loss(w, matrix))
    size = losses[0].columns.shape[1]
    # Reserve a small margin on each metric and reward both average and worst-window core gain.
    margin = np.full(5, 1e-5)
    if robust:
        margin = np.array([.0002, .0002, .004, .004, .003])
    if gated == "history":
        margin = np.array([.0002, .0002, .002, .002, .001])
    max_mass = .8
    max_weight = .35

    def objective(x):
        return .75 * x[-1] + .25 * np.mean([loss.evaluate(x[:-1])[0][:2].mean() for loss in losses])

    def objective_jac(x):
        jac = np.mean([loss.evaluate(x[:-1])[1][:2].mean(axis=0) for loss in losses], axis=0)
        return np.r_[.25 * jac, .75]

    def constraints(x):
        parts = [np.r_[-v - margin, x[-1] - v[:2].mean()] for v, _ in
                 (loss.evaluate(x[:-1]) for loss in losses)]
        return np.r_[max_mass - x[:-1].sum(), *parts]

    def constraints_jac(x):
        parts = [np.vstack((np.column_stack((-j, np.zeros(5))), np.r_[-j[:2].mean(axis=0), 1.]))
                 for _, j in (loss.evaluate(x[:-1]) for loss in losses)]
        return np.vstack((np.r_[-np.ones(size), 0.], *parts))

    solution = minimize(objective, np.zeros(size + 1), jac=objective_jac, method="SLSQP",
                        bounds=[(0., max_weight)] * size + [(-1., 0.)],
                        constraints={"type": "ineq", "fun": constraints, "jac": constraints_jac},
                        options={"maxiter": 350, "ftol": 1e-12})
    coefficients = solution.x[:n].copy()
    if signed:
        coefficients -= solution.x[n:2 * n]
    weights = dict(zip(names, coefficients.tolist()))
    changes = {label(w.origin): change(w.truth, w.incumbent[:len(w.truth)], predict(w, gated, weights)[:len(w.truth)])
               for w in windows}
    eligible = bool(solution.success and np.min(constraints(solution.x)) >= -1e-8
                    and all(row["passes"] for row in changes.values()))
    return {"gated": gated, "signed": signed, "weights": weights, "objective": float(solution.fun),
            "success": bool(solution.success), "message": str(solution.message), "iterations": int(solution.nit),
            "eligible": eligible, "required_gain_pct": keyed(100 * margin), "fitting_windows": changes}


def predict(w, gated, weights):
    basis = directions(w, gated)
    if set(basis) != set(weights) or sum(abs(value) for value in weights.values()) > .80000001:
        raise ValueError("Frozen fusion weights are invalid")
    return w.incumbent + sum(weights[key] * value for key, value in basis.items())


def select(arms_to_fit, extra_early=False):
    path = RESULTS / "selection.json"
    if path.exists():
        raise FileExistsError(f"Frozen selection already exists at {path}")
    origins = (EARLY, *DEV) if extra_early else DEV
    windows, _ = load_windows(origins, with_bank=True)
    arms = {name: fit_arm(list(windows.values()), signed, gated, arms_to_fit == ROBUST_ARMS)
            for name, signed, gated in arms_to_fit}
    eligible = [name for name, fit in arms.items() if fit["eligible"]]
    picked = min(eligible, key=lambda name: arms[name]["objective"], default=None)
    write_json(path, {"selected_before_acceptance": picked, "fit_original_origins": [861, 1150],
                      "auxiliary_fit_weekday_rows": [EARLY, DEV[0]] if extra_early else None,
                      "acceptance_original_origin": 1439, "max_expert_L1_weight": .8,
                      "method_sha256": phase.digest(Path(__file__)), "arms": arms})
    for name, arm in arms.items():
        print(name, arm["eligible"], arm["message"], arm["iterations"], round(100 * arm["objective"], 5))
        print({o: [round(v, 5) for v in row["error_change_pct"].values()]
               for o, row in arm["fitting_windows"].items()})
    print("Frozen", picked, phase.digest(path))


def affine_rmse_check(w, gated, weights, pred):
    basis = directions(w, gated)
    base_residual = w.incumbent - w.truth
    base_mse = np.mean(base_residual ** 2)
    # The weighted pairwise squared disagreement reduces to this variance identity.
    delta = pred - w.incumbent
    weighted_mse = base_mse + sum(a * (np.mean((base_residual + basis[name]) ** 2) - base_mse)
                                 for name, a in weights.items())
    disagreement = sum(a * np.mean(basis[name] ** 2) for name, a in weights.items()) - np.mean(delta ** 2)
    exact = float(np.sqrt(weighted_mse - disagreement))
    np.testing.assert_allclose(exact, scores(w.truth, pred)[1], rtol=1e-12)
    return exact


def evaluate():
    path = RESULTS / "selection.json"
    selected = read_json(path)
    if selected["method_sha256"] != phase.digest(Path(__file__)):
        raise ValueError("Method changed after the selection was frozen")
    picked = selected["selected_before_acceptance"]
    windows, _ = load_windows(ORIGINS, with_bank=True)
    truth = np.concatenate([w.truth for w in windows.values()])
    previous = np.concatenate([w.incumbent for w in windows.values()])
    trials = {}
    for name, fit in selected["arms"].items():
        predictions = {o: predict(w, fit["gated"], fit["weights"]) for o, w in windows.items()}
        checks = {str(phase.ALIGNED_CELL30[o]): change(w.truth, w.incumbent, predictions[o])
                  for o, w in windows.items()}
        for o in DEV:
            if checks[str(phase.ALIGNED_CELL30[o])] != fit["fitting_windows"][str(phase.ALIGNED_CELL30[o])]:
                raise ValueError("Replayed fitting score changed")
        trials[name] = {"windows": checks, "passes": bool(fit["eligible"] and
                        all(row["passes"] for row in checks.values())),
                        "pool_vs_incumbent": change(truth, previous, np.concatenate(list(predictions.values()))),
                        "affine_rmse": {str(phase.ALIGNED_CELL30[o]): affine_rmse_check(
                            w, fit["gated"], fit["weights"], predictions[o]) for o, w in windows.items()}}
    release_arm = picked if picked is not None and trials[picked]["passes"] else None
    if release_arm is None:
        predict_final = lambda w: w.incumbent
    else:
        fit = selected["arms"][release_arm]
        predict_final = lambda w: predict(w, fit["gated"], fit["weights"])
    pred = np.concatenate([predict_final(w) for w in windows.values()])
    incumbent = change(truth, previous, pred)
    references = read_json(PREVIOUS / "results/github_comparison.json")["historical_aligned"]["references"]
    comparisons = {}
    for name, ref in references.items():
        old = np.array([ref["metrics"][k] for k in METRICS])
        comparisons[name] = {"scores": ref["metrics"], "source": ref["source"],
                             "error_change_pct": keyed(100 * (scores(truth, pred) / old - 1))}

    final, template = load_windows((FINAL,), with_bank=True)
    output = predict_final(final[FINAL])
    file = RESULTS / "cell30_WEEKDAY_GUARDED_AFFINE_TEST_1728.csv"
    if release_arm is None:
        previous_file = read_json(PREVIOUS / "results/evaluation.json")["formal"]["file"]
        shutil.copyfile(PREVIOUS / "results" / previous_file, file)
    else:
        frame = pd.DataFrame(output, index=template.index, columns=template.columns)
        frame.to_csv(file, float_format="%.12f", lineterminator="\n")
    reread = pd.read_csv(file, index_col=0)
    if (not reread.index.equals(template.index) or not reread.columns.equals(template.columns)
            or reread.shape != (289, 30) or not np.isfinite(output).all() or (output < 0).any()):
        raise ValueError("Invalid Cell30 test CSV")
    np.testing.assert_allclose(reread.to_numpy(), output, rtol=1e-14, atol=1e-9)
    report = {"selected_before_acceptance": picked, "released_arm": release_arm or "incumbent",
              "selection_sha256": phase.digest(path), "acceptance_origin": phase.ALIGNED_CELL30[CHECK],
              "historical_original_origins": list(phase.ALIGNED_CELL30.values()),
              "pool_vs_incumbent": incumbent, "comparisons": comparisons, "arms": trials,
              "incumbent_source": PREVIOUS_SOURCE, "second_guarded_source": SECOND_SOURCE,
              "formal": {"file": file.name, "sha256": phase.digest(file), "original_origin": 1728,
                         "weekday_input_rows": FINAL, "rows": len(reread), "csv_columns": len(reread.columns) + 1,
                         "first_timestamp": str(reread.index[0]), "last_timestamp": str(reread.index[-1]),
                         "scored": False}}
    write_json(RESULTS / "evaluation.json", report)
    for name, arm in trials.items():
        print(name, arm["passes"], {o: [round(v, 5) for v in row["error_change_pct"].values()]
                                    for o, row in arm["windows"].items()})
    print("Release", report["released_arm"], incumbent, report["formal"])


def main():
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--diagnose", action="store_true")
    stage.add_argument("--select", action="store_true")
    stage.add_argument("--robust-select", action="store_true")
    stage.add_argument("--history-select", action="store_true")
    stage.add_argument("--confidence-select", action="store_true")
    stage.add_argument("--evaluate", action="store_true")
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    RESULTS = args.output
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.diagnose:
        diagnose()
    elif args.select:
        select(ARMS)
    elif args.robust_select:
        select(ROBUST_ARMS)
    elif args.history_select:
        select(HISTORY_ARMS, extra_early=True)
    elif args.confidence_select:
        select(CONFIDENCE_ARMS, extra_early=True)
    else:
        evaluate()


if __name__ == "__main__":
    main()
