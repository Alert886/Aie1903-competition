"""Choose an ensemble on Dec 3-4, confirm on Dec 5, score Dec 6 once."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import METRICS, accept_candidate, calendar_block, load_cell217, relative_mean, score_flat

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SELECT_FIT = "2024-12-03"
SELECT_TUNE = "2024-12-04"
CONFIRM = "2024-12-05"
QUASI = "2024-12-06"
INCUMBENT = {
    "MAE": 322325.40883788164,
    "RMSE": 790778.5476882227,
    "MAPE": 51.51819735447452,
    "M3": 34.38130434119794,
    "M6": 33.52745006802432,
}


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def methods_for(store: dict[str, np.ndarray], day: str) -> list[str]:
    prefix = day + "__"
    return sorted(key[len(prefix) :] for key in store if key.startswith(prefix))


def loss(score: dict, ref: dict) -> float:
    return relative_mean(score, ref)


def wins(score: dict, ref: dict) -> int:
    return sum(score[name] < ref[name] for name in METRICS)


def blend(left: np.ndarray, right: np.ndarray, weight: float) -> np.ndarray:
    return weight * left + (1.0 - weight) * right


def tertile_ids(values: np.ndarray, origin: int) -> np.ndarray:
    median = np.median(values[:origin], axis=0)
    edges = np.quantile(median, [1 / 3, 2 / 3])
    return np.digitize(median, edges)


def freeze_bias(fit_actual, fit_pred, tune_actual, tune_pred):
    """Choose on tune using FIT-only coefficients, then refit for later dates."""
    tune_score = score_flat(tune_actual, tune_pred)
    if fit_pred is None or fit_pred.shape != fit_actual.shape:
        return False, np.ones(tune_pred.shape[1]), tune_score
    fit_bias = np.clip(np.nanmedian(fit_actual / np.maximum(fit_pred, 1.0), axis=0), 0.75, 1.35)
    biased_tune = score_flat(tune_actual, tune_pred * fit_bias)
    use_bias = accept_candidate(biased_tune, tune_score)
    # The enable decision is already frozen. Refit may use the now-observed tune
    # labels for CONFIRM, but the refitted bias must never be scored on tune.
    bias = np.ones(tune_pred.shape[1])
    if use_bias:
        ratios = np.vstack([fit_actual / np.maximum(fit_pred, 1.0), tune_actual / np.maximum(tune_pred, 1.0)])
        bias = np.clip(np.nanmedian(ratios, axis=0), 0.75, 1.35)
    return bool(use_bias), bias, biased_tune


def main() -> None:
    train, test, cols, values = load_cell217(ROOT / "data")
    store = load_npz(OUT / "cpu_preds.npz")
    store.update(load_npz(OUT / "chronos_preds.npz"))
    actual = {}
    stamps = pd.DatetimeIndex(train["timestamp"])
    normalized = stamps.normalize()
    for day in (SELECT_FIT, SELECT_TUNE, CONFIRM, QUASI):
        mask = np.array([str(ts.date()) == day for ts in normalized])
        actual[day] = values[mask]
    ref = score_flat(actual[SELECT_FIT], store[f"{SELECT_FIT}__lgb_l1"])
    atomic = [m for m in methods_for(store, SELECT_FIT) if f"{SELECT_TUNE}__{m}" in store and f"{CONFIRM}__{m}" in store]
    if "predictions" in atomic and "0p5" in atomic:
        atomic.remove("predictions")
    ranked = []
    for method in atomic:
        score = score_flat(actual[SELECT_FIT], store[f"{SELECT_FIT}__{method}"])
        ranked.append((loss(score, ref), method, score))
    ranked.sort()
    print("Dec 3 atomic ranking")
    for item in ranked[:12]:
        print(f"  {item[1]:16} loss {item[0]:.4f} MAPE {item[2]['MAPE']:.2f} RMSE {item[2]['RMSE']:.0f}")

    pool = [method for _, method, _ in ranked[:4]]
    for extra in ("0p5", "0p4", "0p6", "0p3", "0p7"):
        if extra in atomic and extra not in pool:
            pool.append(extra)
    candidates: dict[str, dict[str, np.ndarray]] = {}
    for method in pool:
        candidates[method] = {day: store[f"{day}__{method}"] for day in (SELECT_TUNE, CONFIRM, QUASI, "test") if f"{day}__{method}" in store or day == "test" and f"test__{method}" in store}
        candidates[method] = {
            day: store[f"{day}__{method}"]
            for day in (SELECT_FIT, SELECT_TUNE, CONFIRM, QUASI, "test")
            if f"{day}__{method}" in store
        }

    def add(name: str, arrays: dict[str, np.ndarray]) -> None:
        if all(day in arrays for day in (SELECT_TUNE, CONFIRM, QUASI, "test")):
            candidates[name] = arrays

    for left, right in itertools.combinations(pool, 2):
        for weight in (0.25, 0.5, 0.75):
            arrays = {}
            for day in (SELECT_FIT, SELECT_TUNE, CONFIRM, QUASI, "test"):
                if f"{day}__{left}" in store and f"{day}__{right}" in store:
                    arrays[day] = blend(store[f"{day}__{left}"], store[f"{day}__{right}"], weight)
            add(f"{left}*{weight}+{right}", arrays)

    origin = int(np.flatnonzero(np.array([str(ts.date()) == SELECT_FIT for ts in normalized]))[0])
    buckets = tertile_ids(values, origin)
    tertile_pool = pool[:5]
    best_tertile = None
    best_tertile_loss = np.inf
    for assignment in itertools.product(tertile_pool, repeat=3):
        pred = np.empty_like(store[f"{SELECT_TUNE}__{tertile_pool[0]}"])
        for bucket, method in enumerate(assignment):
            cols_on = buckets == bucket
            pred[:, cols_on] = store[f"{SELECT_TUNE}__{method}"][:, cols_on]
        current = loss(score_flat(actual[SELECT_TUNE], pred), ref)
        if current < best_tertile_loss:
            best_tertile_loss = current
            best_tertile = assignment
    if best_tertile is not None:
        arrays = {}
        for day in (SELECT_TUNE, CONFIRM, QUASI, "test"):
            pred = np.empty_like(store[f"{day}__{best_tertile[0]}"])
            for bucket, method in enumerate(best_tertile):
                cols_on = buckets == bucket
                pred[:, cols_on] = store[f"{day}__{method}"][:, cols_on]
            arrays[day] = pred
        add("tertile:" + "|".join(best_tertile), arrays)
        print("best tertile on Dec 4", best_tertile, "loss", round(best_tertile_loss, 4))

    scored = []
    for name, arrays in candidates.items():
        if SELECT_TUNE not in arrays:
            continue
        score = score_flat(actual[SELECT_TUNE], arrays[SELECT_TUNE])
        scored.append((loss(score, ref), name, score))
    scored.sort()
    print("Dec 4 candidates")
    for item in scored[:8]:
        print(f"  {item[1]:40} loss {item[0]:.4f} MAPE {item[2]['MAPE']:.2f} RMSE {item[2]['RMSE']:.0f}")

    chosen_name = scored[0][1]
    chosen = candidates[chosen_name]
    print("FROZEN", chosen_name)

    # Dec 4 evaluates a bias fitted ONLY on Dec 3. After deciding, refit for Dec 5.
    if SELECT_FIT in chosen:
        fit_pred = chosen[SELECT_FIT]
    elif f"{SELECT_FIT}__{chosen_name}" in store:
        fit_pred = store[f"{SELECT_FIT}__{chosen_name}"]
    else:
        fit_pred = None
    use_bias, bias, biased_tune = freeze_bias(actual[SELECT_FIT], fit_pred, actual[SELECT_TUNE], chosen[SELECT_TUNE])
    print("bias", "on" if use_bias else "off", {k: round(biased_tune[k], 3) for k in METRICS})

    def finalize(pred: np.ndarray) -> np.ndarray:
        return pred * bias if use_bias else pred

    confirm_score = score_flat(actual[CONFIRM], finalize(chosen[CONFIRM]))
    confirm_ref = score_flat(actual[CONFIRM], store[f"{CONFIRM}__lgb_l1"])
    passed = chosen_name != "lgb_l1" and accept_candidate(confirm_score, confirm_ref)
    print("CONFIRM", chosen_name, "pass" if passed else "fail", {k: round(confirm_score[k], 3) for k in METRICS})
    summary = calendar_block(
        chosen_name,
        passed,
        use_bias=use_bias,
        confirm=confirm_score,
        dec3_top=[(name, score) for _, name, score in ranked[:8]],
    )
    (OUT / "search_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print("KEEP_INCUMBENT")


if __name__ == "__main__":
    main()
