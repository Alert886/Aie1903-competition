"""Fit and verify a flow-gated ensemble on the original Grid273 R70 windows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
COMPETITION = HERE.parents[2]
R70 = COMPETITION / "round66_grid273_sunday_protocol_20261104"
DATA = COMPETITION / "portal_routes_20261031" / "data" / "grid273"
HORIZON = 289
FORWARD = (336, 625, 861, 1150, 1439)
DEV = ("sunday", *FORWARD)
FINAL = 1728
METRICS = ("MAE", "RMSE", "MAPE", "MAPE_ge_10000", "MAPE_ge_100000")
WEIGHTS = np.array([.30, .30, .10, .15, .15])
FAMILIES = {
    "chronos": "raw",
    "timesfm": "asinh",
    "timestral": "raw",
    "t0gamma": "asinh",
    "t0beta": "asinh",
    "toto1b": "asinh_joint",
    "toto22m": "asinh_joint",
}


def read_frame(path):
    return pd.read_csv(path, index_col=0)


def read_window(window, train, weekday, sunday):
    tag, origin = ("wk", 1440) if window == "sunday" else ("fwd", window)
    folder = R70 / "predictions" / tag / str(origin)
    anchor = np.load(folder / "grand_pareto_5m.npy")
    peak = np.load(folder / "peak_boost_350k.npy")
    history = weekday if tag == "wk" else train[:origin]
    truth = sunday if tag == "wk" else train[origin:origin + HORIZON]
    return tag, origin, history, truth, anchor, peak


def load_quantile(tag, origin, family, representation, levels):
    path = R70 / "gpu" / "foundation" / tag / family / representation / str(origin)
    metadata = json.loads((path / "complete.json").read_text(encoding="utf-8"))
    if metadata["max_observation"] != origin - 1:
        raise ValueError(f"Wrong observation boundary in {path}")
    values = np.load(path / "quantiles.npy", mmap_mode="r")
    quantiles = np.asarray(metadata["levels"])
    indices = [int(np.argmin(abs(quantiles - level))) for level in levels]
    if not np.allclose(quantiles[indices], levels):
        raise ValueError(f"Unexpected quantiles in {path}")
    return values[indices].astype(np.float32)


def historical_profile(history, origin):
    clock = np.arange(origin, origin + HORIZON) % 288
    days = min(len(history) // 288, 5)
    lag = clock[None, :] + 288 * np.arange(days)[:, None]
    # Use complete, observed days and adjacent clock slots without crossing days.
    samples = np.concatenate(
        [history[lag - clock + (clock + offset) % 288] for offset in (-2, 0, 2)]
    )
    median = np.median(samples, axis=0)
    harmonic = 1.0 / np.mean(1.0 / np.maximum(samples, 1.0), axis=0)
    return median.astype(np.float32), harmonic.astype(np.float32)


def band_weights(anchor):
    log_flow = np.log10(np.maximum(anchor, 1.))
    boundaries = (3.0, 4.0, 5.0, 5.8)
    ramps = [np.clip((log_flow - edge + .22) / .44, 0, 1) for edge in boundaries]
    return [1 - ramps[0], *(a - b for a, b in zip(ramps, ramps[1:])), ramps[-1]]


def build_bank(window, train, weekday, sunday):
    tag, origin, history, truth, anchor, peak = read_window(window, train, weekday, sunday)
    low, mid, high = np.stack([
        load_quantile(tag, origin, family, representation, (.1, .5, .9))
        for family, representation in FAMILIES.items()
    ], axis=1)
    median, harmonic = historical_profile(history, origin)
    consensus = np.median(mid, axis=0)
    lower = np.median(low, axis=0)
    crest = np.mean(mid, axis=0) + .16 * np.mean(high - mid, axis=0)
    tiny_probability = np.mean(low <= np.maximum(25, .05 * anchor), axis=0)
    crash_gate = np.clip((tiny_probability - .25) / .45, 0, 1)
    crash_gate *= np.clip((.25 - harmonic / np.maximum(anchor, 1.)) / .20, 0, 1)
    crash = anchor + crash_gate * (np.minimum(harmonic, anchor) - anchor)
    variants = (
        {"floor": np.ones_like(anchor), "harmonic": harmonic, "lower": lower,
         "consensus": consensus},
        {"crash": crash, "harmonic": harmonic, "lower": lower, "consensus": consensus,
         "clock": median, "up15": 1.15 * anchor, "down15": .85 * anchor},
        {"crash": crash, "harmonic": harmonic, "consensus": consensus, "clock": median,
         "crest": crest, "up15": 1.15 * anchor, "down15": .85 * anchor},
        {"crash": crash, "consensus": consensus, "clock": median, "crest": crest,
         "peak": peak, "up15": 1.15 * anchor, "down15": .85 * anchor},
        {"peak": peak, "consensus": consensus, "crest": crest, "clock": median,
         **dict(zip(FAMILIES, mid)), "up15": 1.15 * anchor, "down15": .85 * anchor},
    )
    columns, groups, names = [], [], []
    for index, (gate, group) in enumerate(zip(band_weights(anchor), variants)):
        first = len(columns)
        for name, prediction in group.items():
            columns.append((gate * (np.maximum(prediction, 1.) - anchor)).astype(np.float32))
            names.append(f"{index}:{name}")
        groups.append(slice(first, len(columns)))
    delta = np.stack(columns, axis=-1)
    if window == "sunday":
        anchor, delta = anchor[:len(truth)], delta[:len(truth)]
    if not np.isfinite(delta).all():
        raise ValueError(f"Invalid predictions in {window}")
    return anchor, truth, delta, groups, names


def metrics(truth, prediction):
    if truth.shape != prediction.shape or not np.isfinite(prediction).all() or (prediction < 0).any():
        raise ValueError("Forecast shape or numeric domain is invalid")
    error = abs(prediction - truth)
    return np.array([error.mean(), np.sqrt(np.mean(error ** 2)), *[
        100. * np.mean(error[mask] / truth[mask])
        for mask in (truth > 0., truth >= 1e4, truth >= 1e5)
    ]])


class Risk:
    """Normalized metrics and analytical gradient with respect to blend weights."""

    def __init__(self, anchor, truth, delta, reference=None):
        self.baseline = metrics(truth, anchor if reference is None else reference)
        self.delta = np.ascontiguousarray(delta.reshape(-1, delta.shape[-1]))
        self.error = (anchor - truth).ravel().astype(np.float32)
        y = truth.ravel()
        self.absolute = np.zeros((4, len(y)), dtype=np.float32)
        self.absolute[0] = 1 / (len(y) * self.baseline[0])
        for row, cutoff in enumerate((0., 1e4, 1e5), start=1):
            mask = y > 0 if cutoff == 0 else y >= cutoff
            self.absolute[row, mask] = 100 / (mask.sum() * self.baseline[row + 1] * y[mask])
        self.cached = None

    def evaluate(self, coefficients):
        if self.cached is not None and np.array_equal(self.cached[0], coefficients):
            return self.cached[1:]
        error = self.error + self.delta @ coefficients.astype(np.float32)
        rmse = np.linalg.norm(error) / np.sqrt(len(error))
        ratio = np.insert(self.absolute @ abs(error), 1, rmse / self.baseline[1])
        absolute_derivative = self.absolute * np.sign(error)
        rmse_derivative = error / (len(error) * rmse * self.baseline[1])
        derivative = np.insert(absolute_derivative, 1, rmse_derivative, axis=0) @ self.delta
        self.cached = coefficients.copy(), ratio.astype(float), derivative.astype(float)
        return self.cached[1:]


def fit(risks, names, groups, objective_windows, guard_windows, cap, penalty,
        guard_metrics=(0, 1, 2, 3, 4), objective_weights=WEIGHTS, target=None,
        balance_temperature=None):
    def objective(coef):
        outputs = [risks[o].evaluate(coef) for o in objective_windows]
        ratios, derivatives = map(np.array, zip(*outputs))
        scores = ratios @ objective_weights
        jacobian = objective_weights @ derivatives
        if balance_temperature is None:
            risk, gradient = scores.mean(), jacobian.mean(axis=0)
        else:
            offset = scores.max()
            softmax = np.exp((scores - offset) / balance_temperature)
            risk = offset + balance_temperature * np.log(softmax.mean())
            gradient = (softmax / softmax.sum()) @ jacobian
        return risk + penalty * (coef @ coef), gradient + 2 * penalty * coef

    def guard(coef):
        return np.concatenate([1. - risks[o].evaluate(coef)[0][list(guard_metrics)]
                               for o in guard_windows])

    def guard_jac(coef):
        return -np.concatenate([risks[o].evaluate(coef)[1][list(guard_metrics)]
                                for o in guard_windows])

    group_matrix = np.zeros((len(groups), len(names)))
    for row, group in zip(group_matrix, groups):
        row[group] = 1
    constraints = [
        {"type": "ineq", "fun": lambda x: cap - group_matrix @ x,
         "jac": lambda _: -group_matrix},
        {"type": "ineq", "fun": guard, "jac": guard_jac},
    ]
    if target is not None:
        constraints.append({
            "type": "ineq",
            "fun": lambda x: np.array([1 - target - WEIGHTS @ risks[o].evaluate(x)[0]
                                       for o in objective_windows]),
            "jac": lambda x: -np.array([WEIGHTS @ risks[o].evaluate(x)[1]
                                        for o in objective_windows]),
        })
    return minimize(
        objective, np.zeros(len(names)), jac=True, method="SLSQP",
        bounds=[(0, cap)] * len(names), constraints=constraints,
        options={"maxiter": 100, "ftol": 1e-8},
    )


def score_window(bank, coef):
    anchor, truth, delta = bank[:3]
    prediction = anchor + delta @ coef.astype(np.float32)
    baseline, candidate = metrics(truth, anchor), metrics(truth, prediction)
    gain = 100 * (1 - candidate / baseline)
    return {
        "baseline": dict(zip(METRICS, baseline)),
        "candidate": dict(zip(METRICS, candidate)),
        "improvement_pct": dict(zip(METRICS, gain)),
        "weighted_improvement_pct": float(WEIGHTS @ gain),
        "all_five_non_degrading": bool(np.all(candidate <= baseline + 1e-9)),
    }


def read_inputs():
    plan = json.loads((R70 / "plan.json").read_text(encoding="utf-8"))
    split = plan["sunday_holdout"]
    expected = {
        DATA / "grid_train.csv": plan["forward_prefixes"][-1]["sha256"],
        R70 / "weekday_train.csv": split["weekday_train_sha256"],
        R70 / "sunday_development_LOCAL_ONLY.csv": split["sunday_sha256"],
    }
    for path, digest in expected.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"R70 split data changed: {path.name}")
    train = read_frame(DATA / "grid_train.csv")
    template = read_frame(DATA / "grid_test.csv")
    weekday = read_frame(R70 / "weekday_train.csv")
    sunday = read_frame(R70 / "sunday_development_LOCAL_ONLY.csv")
    if (len(train), len(template), len(weekday), len(sunday)) != (1728, 289, 1438, 288):
        raise ValueError("R70 split changed")
    if not all(frame.columns.equals(train.columns) for frame in (template, weekday, sunday)):
        raise ValueError("Grid column identity changed")
    return train, template, weekday, sunday


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    train, template, weekday, sunday = read_inputs()
    args_bank = train.to_numpy(float), weekday.to_numpy(float), sunday.to_numpy(float)
    banks = {window: build_bank(window, *args_bank) for window in DEV}
    groups, names = banks[861][3:]
    risks = {window: Risk(*bank[:3]) for window, bank in banks.items()}
    configs = (
        ("forward_fit", (861, 1150), (861, 1150), .65, .001),
        ("forward_fit_conservative", (861, 1150), (861, 1150), .35, .003),
        ("sunday_guard", (861, 1150), ("sunday", 861, 1150), .65, .001),
        ("all_window_guard", (861, 1150), DEV, .65, .001),
        ("all_window_guard_wide", (861, 1150), DEV, 1., .0003),
    )
    results = []
    for name, fit_windows, guard_windows, cap, penalty in configs:
        fit_result = fit(risks, names, groups, fit_windows, guard_windows, cap, penalty)
        coefficients = fit_result.x
        scores = {str(window): score_window(bank, coefficients) for window, bank in banks.items()}
        results.append(dict(name=name, fit=list(fit_windows), guard=list(guard_windows),
                            optimizer_converged=bool(fit_result.success), iterations=fit_result.nit,
                            optimizer_message=fit_result.message, scores=scores,
                            coefficients=dict(zip(names, coefficients))))
        print(name, fit_result.success, fit_result.nit, [
            (window, round(row["weighted_improvement_pct"], 4), row["all_five_non_degrading"])
            for window, row in scores.items()
        ], flush=True)
    (args.results / "search.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
