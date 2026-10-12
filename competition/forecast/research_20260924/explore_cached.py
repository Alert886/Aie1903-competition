"""Small preregistered CPU-only exploration. Never replaces the current CSV.

Run: python forecast/research_20260924/explore_cached.py
12-03 fits residuals, 12-04 chooses exactly ONE challenger, 12-05 confirms.
Only a confirmed challenger is scored on 12-06. Existing baseline is reproduced.
These dates have previously been used in the project: results are exploratory.
"""
from pathlib import Path
import hashlib
import json
import platform
import sys
import warnings

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from common import METRICS, history_cube, load_cell217, score_flat
from try_plans import Bundle, PAST, apply_slot, slot_correction

DAYS = ["2024-12-03", "2024-12-04", "2024-12-05", "2024-12-06"]
VARIANTS = ["slot_box13", "slot_fourier4", "slot_fourier8", "cell_shrink10",
            "cell_shrink25", "fourier4_cell10", "origin_bridge", "pred_box5_25",
            "pred_box13_25"]


def read_npz(name):
    with np.load(ROOT / "results" / name, allow_pickle=False) as pack:
        return {key: pack[key] for key in pack.files}


def comparable(pred, target):
    assert pred.shape == target.shape and np.isfinite(pred).all()
    return {key: score_flat(target, pred)[key] for key in METRICS}


def compare(score, reference):
    ratios = np.array([score[m] / reference[m] for m in METRICS])
    return {"normalized_mean": float(ratios.mean()), "wins": int((ratios < 1).sum()),
            "worst_relative": float(ratios.max() - 1)}


def fourier(signal, harmonics):
    spectrum = np.fft.rfft(signal)
    spectrum[harmonics + 1:] = 0
    return np.fft.irfft(spectrum, n=len(signal))


def box(signal, width, circular=False):
    half = width // 2
    if circular:
        return sum(np.roll(signal, offset, axis=0) for offset in range(-half, half + 1)) / width
    pads = [(half, half)] + [(0, 0)] * (signal.ndim - 1)
    padded = np.pad(signal, pads, mode="edge")
    return sum(padded[offset: offset + len(signal)] for offset in range(width)) / width


def main():
    np.random.seed(20260924)
    specs = {"variants": VARIANTS, "fit": DAYS[0], "tune": DAYS[1], "confirm": DAYS[2],
             "audit": DAYS[3], "selection": "Dec4 normalized mean < 1; wins >= 3; worst <= 2%; select once, no fallback through Dec5 candidates",
             "seed": 20260924}
    (OUT / "experiment_plan.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")
    train, test, cols, values = load_cell217(ROOT / "data")
    stamps = pd.DatetimeIndex(train.timestamp)
    chronos, timesfm, cpu = [read_npz(f) for f in ("chronos_preds.npz", "timesfm_preds.npz", "cpu_preds.npz")]
    bundle = Bundle(chronos, timesfm, cpu, stamps, values)

    def incumbent(day):
        return apply_slot(bundle.current(day), bundle.day_slots[day], slot_correction(bundle, PAST[day]), .5)

    def variant(name, day):
        current = bundle.current(day)
        corr = slot_correction(bundle, PAST[day])
        if name in ("slot_fourier4", "fourier4_cell10"):
            corr = fourier(corr, 4)
        elif name == "slot_fourier8":
            corr = fourier(corr, 8)
        elif name == "slot_box13":
            corr = box(corr, 13, circular=True)
        pred = apply_slot(current, bundle.day_slots[day], corr, .5)
        if name in ("cell_shrink10", "cell_shrink25", "fourier4_cell10"):
            resid = np.vstack([np.log(np.maximum(bundle.actual[d], 1)) - np.log(np.maximum(bundle.current(d), 1)) - .5 * corr[bundle.day_slots[d]][:, None] for d in PAST[day]])
            cell = np.clip(np.median(resid, axis=0), -np.log(1.25), np.log(1.25))
            shrink = .25 if name == "cell_shrink25" else .1
            pred *= np.exp(shrink * cell)
        elif name == "origin_bridge":
            # Earlier-day model errors are observed by the target origin.
            prev = PAST[day][-1]
            delta = np.median(np.log(np.maximum(bundle.actual[prev][-36:], 1)) - np.log(np.maximum(bundle.current(prev)[-36:], 1)), axis=0)
            delta = np.clip(delta, -np.log(2), np.log(2))
            pred *= np.exp(.2 * np.exp(-np.arange(len(pred))[:, None] / 36) * delta)
        elif name.startswith("pred_box"):
            width = int(name.split("_")[1][3:])
            pred = .75 * pred + .25 * box(pred, width)
        return np.clip(pred, 0, None)

    base_scores = {day: comparable(incumbent(day), bundle.actual[day]) for day in DAYS[1:]}
    expected = json.loads((ROOT / "results" / "plans_summary.json").read_text(encoding="utf-8"))["quasi"]
    assert all(abs(base_scores[DAYS[3]][m] - expected[m]) < 1e-6 for m in METRICS)
    disk = pd.read_csv(ROOT / "results" / "cell_217_candidate.csv", parse_dates=["timestamp"])
    rebuilt = incumbent("test")
    assert disk.timestamp.equals(test.timestamp) and list(disk.columns) == list(test.columns)
    disk_values = disk[cols].to_numpy()
    assert np.isfinite(disk_values).all() and (disk_values >= 0).all()
    np.testing.assert_allclose(rebuilt, disk_values, rtol=1e-12, atol=1e-8)
    checks = {"candidate_shape": list(disk_values.shape), "candidate_max_abs_reconstruction_error": float(np.max(np.abs(rebuilt - disk_values))),
              "candidate_sha256": hashlib.sha256((ROOT / "results" / "cell_217_candidate.csv").read_bytes()).hexdigest(),
              "baseline_dec6_matches_summary": True,
              "train_nulls": int(train.isna().sum().sum()), "regular_5min": bool((stamps[1:] - stamps[:-1] == pd.Timedelta(minutes=5)).all()),
              "test_target_all_blank": bool(test[cols].isna().all().all()),
              "train_quantiles": dict(zip(["min", "p01", "p50", "p99", "max"], np.quantile(values, [0, .01, .5, .99, 1]).tolist()))}
    cube = history_cube(values, np.arange(1728, 2017), 1728)
    checks["history_cube"] = {"shape": list(cube.shape), "first_step_lags": int(np.isfinite(cube[:, 0, 0]).sum()), "expected_first_step_lags": 6, "last_step_lags": int(np.isfinite(cube[:, -1, 0]).sum()), "expected_last_step_lags": 6}
    checks["bad_cpu_arrays"] = {key: {"nonfinite": int((~np.isfinite(arr)).sum()), "bad_row_ids": np.flatnonzero(~np.isfinite(arr).all(axis=1)).tolist()} for key, arr in cpu.items() if not np.isfinite(arr).all()}
    cov, short = read_npz("chronos_cov.npz"), read_npz("timesfm_short.npz")
    checks["round2_colliding_keys"] = sorted(set(cov) & set(short))
    checks["sum_loss_for_identical_scores"] = 5.0

    rows = []
    for name in VARIANTS:
        score = comparable(variant(name, DAYS[1]), bundle.actual[DAYS[1]])
        rows.append({"method": name, "day": DAYS[1], **score, **compare(score, base_scores[DAYS[1]])})
    eligible = [r for r in rows if r["normalized_mean"] < 1 and r["wins"] >= 3 and r["worst_relative"] <= .02]
    chosen = min(eligible, key=lambda row: row["normalized_mean"])["method"] if eligible else None
    selected = {"chosen_on_dec4": chosen, "confirmed": False, "audit_evaluated": False, "adopted": False}
    # Freeze the choice before reading any challenger confirmation scores.
    (OUT / "selection_frozen.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    if chosen:
        confirm = comparable(variant(chosen, DAYS[2]), bundle.actual[DAYS[2]])
        comparison = compare(confirm, base_scores[DAYS[2]])
        selected.update(confirm=confirm, confirm_comparison=comparison)
        selected["confirmed"] = comparison["normalized_mean"] < 1 and comparison["wins"] >= 3 and comparison["worst_relative"] <= .02
        rows.append({"method": chosen, "day": DAYS[2], **confirm, **comparison})
        if selected["confirmed"]:
            audit_pred = variant(chosen, DAYS[3])
            audit = comparable(audit_pred, bundle.actual[DAYS[3]])
            selected.update(audit_evaluated=True, audit=audit, audit_comparison=compare(audit, base_scores[DAYS[3]]))
            rows.append({"method": chosen, "day": DAYS[3], **audit, **selected["audit_comparison"]})
            np.savez_compressed(OUT / "challenger_backtests.npz", **{d: variant(chosen, d) for d in DAYS[1:]})
            # No automatic candidate promotion: shifted-origin model validation is still missing.

    # Recheck only Dec4 for the cache-name/acceptance bugs; no fresh Dec5 tuning.
    cache_rows = []
    for model_name, arrays in [("chronos_cov", cov), ("timesfm_short", short)]:
        for key, arr in arrays.items():
            if not key.startswith(DAYS[1] + "__"):
                continue
            score = comparable(arr, bundle.actual[DAYS[1]])
            cache_rows.append({"method": model_name + "__" + key.split("__", 1)[1], "day": DAYS[1], **score, **compare(score, base_scores[DAYS[1]])})

    # Error concentration, correlations, and quantile coverage on the tuning day only.
    actual = bundle.actual[DAYS[1]]
    error = incumbent(DAYS[1]) - actual
    ae, se, ape = np.abs(error), error**2, np.abs(error) / actual
    cell_table = pd.DataFrame({"cell": cols, "MAE": ae.mean(axis=0), "RMSE": np.sqrt(se.mean(axis=0)), "MAPE": ape.mean(axis=0)*100,
                               "MAE_share": ae.sum(axis=0)/ae.sum(), "SSE_share": se.sum(axis=0)/se.sum(), "APE_share": ape.sum(axis=0)/ape.sum()})
    cell_table.to_csv(OUT / "dec4_error_by_cell.csv", index=False)
    chrono_avg = .5*(chronos[f"{DAYS[1]}__0p4"]+chronos[f"{DAYS[1]}__0p5"])
    times_avg = .5*(timesfm[f"{DAYS[1]}__q40"]+timesfm[f"{DAYS[1]}__q50"])
    ce, te = chrono_avg-actual, times_avg-actual
    diagnostics = {"top10_sse_share": float(np.sort(cell_table.SSE_share)[-10:].sum()), "top10_ape_share": float(np.sort(cell_table.APE_share)[-10:].sum()),
                   "top_sse_cells": cell_table.nlargest(5, "SSE_share").to_dict(orient="records"),
                   "top_ape_cells": cell_table.nlargest(5, "APE_share").to_dict(orient="records"),
                   "base_model_error_corr_raw": float(np.corrcoef(ce.ravel(), te.ravel())[0, 1]),
                   "base_model_error_corr_relative": float(np.corrcoef((ce/actual).ravel(), (te/actual).ravel())[0, 1]),
                   "coverage": {model: {q: float((actual <= arrays[f'{DAYS[1]}__{q}']).mean()) for q in quantiles} for model, arrays, quantiles in [("chronos", chronos, ["0p3", "0p4", "0p5", "0p6", "0p7"]), ("timesfm", timesfm, ["q40", "q50"])]}}
    # Reconstruct daily shape correlations without using labels after Dec4 origin.
    origin = int(np.flatnonzero(stamps.normalize() == pd.Timestamp(DAYS[1]))[0])
    before = np.log1p(values[:origin])
    slots = (stamps[:origin].hour*12+stamps[:origin].minute//5).to_numpy()
    profile = np.array([np.median(before[slots == s], axis=0) for s in range(288)])
    rawcorr = np.corrcoef(before.T)
    residualcorr = np.corrcoef((before-profile[slots]).T)
    tri = np.triu_indices(len(cols), 1)
    diagnostics["pairwise_corr_log_history"] = dict(zip(["p10", "p50", "p90"], np.quantile(rawcorr[tri], [.1, .5, .9]).tolist()))
    diagnostics["pairwise_corr_deseasoned"] = dict(zip(["p10", "p50", "p90"], np.quantile(residualcorr[tri], [.1, .5, .9]).tolist()))
    normalized = (before-profile[slots]) / np.maximum(np.std(before-profile[slots], axis=0), 1e-6)
    eigenvalues = np.linalg.eigvalsh(np.cov(normalized.T))[::-1]
    diagnostics["deseasoned_variance_top5"] = float(eigenvalues[:5].sum()/eigenvalues.sum())

    result = {"environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform()},
              "checks": checks, "baseline": base_scores, "selection": selected, "diagnostics_dec4": diagnostics}
    (OUT / "exploration_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "experiment_scores.csv", index=False)
    pd.DataFrame(cache_rows).to_csv(OUT / "cache_reaudit_dec4.csv", index=False)
    print(json.dumps({"baseline": base_scores, "selection": selected, "checks": checks}, indent=2))
    print(pd.DataFrame(rows).sort_values(["day", "normalized_mean"]).to_string(index=False))


if __name__ == "__main__":
    main()
