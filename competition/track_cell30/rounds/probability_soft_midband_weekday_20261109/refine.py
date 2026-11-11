"""Refine the frozen probability predictor using only mid-band soft residuals."""

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
FLOW = HERE.parent / "flow_band_training_weekday_20261109"
sys.path.insert(0, str(FLOW))
import experiment as source


base = source.base
RESULT = HERE / "results"
CSV = "cell30_WEEKDAY_PROBABILITY_SOFT_MIDBAND_TEST_1728.csv"
ARMS = (("direct", False, False), ("supported", True, False), ("signed_supported", True, True))
SCENARIO_ARMS = (("expected_agreement", "agreement", False), ("expected_mix", "prior_mix", False))
LIMIT = .78
BAND = (1e6, 3e6)
OFFICIAL = "https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-second-guarded-official-20261108"


@dataclass
class Case:
    window: object
    probability: np.ndarray
    donors: dict


def source_locks():
    locks = {}
    for name, stage in (("probability_shrunk", "conditional"), ("soft", "initial_replay")):
        folder = FLOW / "results" / stage
        path = folder / "selection.json"
        lock = base.read_json(path)
        report = base.read_json(folder / "evaluation.json")
        if (lock["method_sha256"] != source.source_hash()
                or report["selection_sha256"] != base.phase.digest(path)):
            raise ValueError("Frozen flow source identity changed")
        locks[name] = {"weights": lock["arms"][name]["weights"], "selection_sha256": base.phase.digest(path),
                       "scores": report["arms"][name]["windows"]}
    return locks


def method_hash(locks):
    return {"refine.py": base.phase.digest(Path(__file__)), "flow_method": source.source_hash(),
            "flow_selections": {name: v["selection_sha256"] for name, v in locks.items()}}


def assemble(w, history, locks):
    c, _ = source.conditional_banks(w, history)
    d, _ = source.banks(w, history)
    c, d = c["probability_shrunk"], d["soft"]
    p = source.predict(w, c, locks["probability_shrunk"]["weights"])
    soft = source.predict(w, d, locks["soft"]["weights"])
    if w.origin in base.ORIGINS:
        for name, arr in (("probability_shrunk", p), ("soft", soft)):
            archived = locks[name]["scores"][base.label(w.origin)]["new"]
            np.testing.assert_allclose(base.scores(w.truth, arr), list(archived.values()), rtol=1e-12)
    return Case(w, p, {"soft_locked": soft, **{name: w.incumbent + d[name] for name in
                                               ("rmse", "mae", "mask1", "mask2", "night_rmse", "peak_rmse")}})


def design(c, supported):
    if supported in ("agreement", "prior_mix"):
        return scenario_design(c, supported)
    p, s = c.probability, c.window.snapshot
    gate = base.phase.gate
    inside = gate(p, BAND[0], 1.18e6) * (1 - gate(p, 2.72e6, BAND[1]))
    d = {name: np.clip(proposal - p, -.34 * p, .34 * p) for name, proposal in c.donors.items()}
    if not supported:
        return {name: inside * v for name, v in d.items()}
    lower = 1 - gate(p, 1.38e6, 1.9e6)
    upper = gate(p, 1.6e6, 2.24e6)
    high_prob = gate(s["p2"], .45, .84)
    clock_mean = s["x"][..., 2] * s["scale"]
    room = gate(clock_mean / np.maximum(p, 1.), .82, 1.16)
    night = (s["phase"] == 7)[:, None]
    additions = {"rmse_lower": lower * d["rmse"], "rmse_upper": upper * d["rmse"],
                 "rmse_rise_supported": np.maximum(d["rmse"], 0.) * high_prob * room,
                 "rmse_rise_upper": np.maximum(d["rmse"], 0.) * high_prob * upper,
                 "rmse_trim": np.minimum(d["rmse"], 0.),
                 "rmse_trim_uncertain": np.minimum(d["rmse"], 0.) * (1 - high_prob),
                 "rmse_day": (1 - night) * d["rmse"],
                 "mae_lower": lower * d["mae"], "mae_upper": upper * d["mae"],
                 "mask1_lower": lower * d["mask1"], "mask2_upper": upper * d["mask2"]}
    return {name: inside * v for name, v in (d | additions).items()}


def preference(sample, weights, p):
    weights = np.broadcast_to(weights, sample.shape)
    sign = np.sign(sample - p)

    def avg(values, w):
        return np.divide((values * w).sum(axis=0), w.sum(axis=0), out=np.zeros_like(p), where=w.sum(axis=0) > 0)

    percentage = weights * (sample > 0) / np.maximum(sample, 3e4)
    return np.stack((avg(sign, weights), avg((sample - p) / np.maximum(p, 1.), weights), avg(sign, percentage),
                     avg(sign, percentage * (sample >= 3e5)), avg(sign, percentage * (sample >= 1e6))))


def scenario_design(c, mode):
    w, p = c.window, c.probability
    gate = base.phase.gate
    slots = (w.origin + np.arange(len(p))) % 288
    days = np.arange((w.origin + 287) // 288)
    offset = np.arange(-4, 5, 2)
    idx = 288 * days[:, None, None] + (slots[None, None, :] + offset[None, :, None]) % 288
    history = w.history[np.minimum(idx, w.origin - 1)].reshape(-1, *p.shape)
    recent = .82 ** (days[-1] - days[:, None, None])
    hw = ((idx < w.origin) * recent * np.exp(-abs(offset)[None, :, None] / 3.)).reshape(-1, len(p), 1)
    hist = preference(history, hw, p)
    deciles = np.concatenate(list(w.quantiles.values()), axis=0)
    model = preference(deciles, 1., p)
    consensus = .62 * hist + .38 * model
    result = {}
    for name, delta in design(c, False).items():
        direction = np.sign(delta)
        both = np.minimum(direction * hist, direction * model)
        joined = direction * consensus
        if mode == "agreement":
            support = gate(both.min(axis=0), -.03, .22)
        else:
            support = gate(joined.min(axis=0), .015, .23) * gate(both[:2].min(axis=0), -.21, .04)
        result[name] = delta * support
    return result


def predict(c, supported, weights):
    bank = design(c, supported)
    if set(bank) != set(weights) or sum(abs(x) for x in weights.values()) > LIMIT + 1e-8:
        raise ValueError("Invalid frozen mid-band weights")
    return checked(c, c.probability + sum(weights[name] * delta for name, delta in bank.items()))


def checked(c, pred):
    out = (c.probability < BAND[0]) | (c.probability > BAND[1])
    if (pred < 0).any() or not np.isfinite(pred).all() or not np.array_equal(pred[out], c.probability[out]):
        raise ValueError("Invalid forecast or out-of-band change")
    return pred


def local_design(c):
    p = c.probability
    gate = base.phase.gate
    low = 1 - gate(p, 1.4e6, 1.95e6)
    high = gate(p, 1.65e6, 2.2e6)
    all_heads = design(c, True)
    pieces = {name: all_heads[name] for name in c.donors}
    for k in ("rmse", "mae", "mask1", "mask2", "soft_locked"):
        pieces[f"{k}_low"] = low * all_heads[k]
        pieces[f"{k}_high"] = high * all_heads[k]
    for k in ("rmse_rise_supported", "rmse_rise_upper", "rmse_trim", "rmse_trim_uncertain", "rmse_day"):
        pieces[k] = all_heads[k]
    pieces["rmse_capped"] = np.clip(all_heads["rmse"], -85000., 85000.)
    return pieces


def local_predict(c, rules):
    bank = local_design(c)
    pred = c.probability.copy()
    for col, rule in rules.items():
        idx = int(col)
        pred[:, idx] += rule["weight"] * bank[rule["head"]][:, idx]
    return checked(c, pred)


def forecast(c, arm):
    if "rules" in arm:
        return local_predict(c, arm["rules"])
    return predict(c, arm["supported"], arm["weights"])


def passes(row):
    changes = np.array(list(row["error_change_pct"].values()))
    return bool(changes[1] < -1e-7 and np.all(np.delete(changes, 1) <= 1e-10))


def compare(c, pred):
    y = c.window.truth
    old = base.change(y, c.window.incumbent, pred)
    probability = base.change(y, c.probability, pred)
    return {"vs_probability": probability, "vs_incumbent": old,
            "passes": passes(probability) and passes(old)}


def fit(cases, supported, signed):
    names = list(design(next(iter(cases.values())), supported))
    n = len(names)
    losses, limits = [], []
    for c in cases.values():
        w = c.window
        matrix = np.column_stack([d.ravel() for d in design(c, supported).values()])
        if signed:
            matrix = np.column_stack((matrix, -matrix))
        losses.append(base.Loss(replace(w, incumbent=c.probability), matrix))
        ratio = base.scores(w.truth, w.incumbent) / base.scores(w.truth, c.probability)
        limits.append(np.minimum(ratio - 1., 0.) - 2e-6)
    n_var = losses[0].columns.shape[1]
    # Protect each metric separately. Maximize the weakest RMSE gain with a modest average-gain tie-break.
    unit = np.array([0., 1., 0., 0., 0.])

    def objective(x):
        return -x[-1] + .30 * np.mean([loss.evaluate(x[:-1])[0][1] for loss in losses])

    def jac(x):
        return np.r_[.30 * np.mean([loss.evaluate(x[:-1])[1][1] for loss in losses], axis=0), -1.]

    def constraints(x):
        return np.r_[LIMIT - x[:-1].sum(), *[limit - loss.evaluate(x[:-1])[0] - unit * x[-1]
                                             for loss, limit in zip(losses, limits)]]

    def constraint_jac(x):
        return np.vstack((np.r_[-np.ones(n_var), 0.], *[np.c_[-loss.evaluate(x[:-1])[1], -unit]
                                                        for loss in losses]))

    sol = minimize(objective, np.zeros(n_var + 1), jac=jac, method="SLSQP",
                   bounds=[(0., .32)] * n_var + [(0., .1)],
                   constraints={"type": "ineq", "fun": constraints, "jac": constraint_jac},
                   options={"maxiter": 420, "ftol": 1e-12})
    alpha = sol.x[:n].copy()
    if signed:
        alpha -= sol.x[n:2 * n]
    weights = dict(zip(names, alpha.tolist()))
    scores = {base.label(o): compare(c, predict(c, supported, weights)) for o, c in cases.items()}
    return {"eligible": bool(sol.success and constraints(sol.x).min() >= -1e-8
                             and all(row["passes"] for row in scores.values())),
            "supported": supported, "signed": signed, "weights": weights, "fitting": scores,
            "objective": float(sol.fun), "status": str(sol.message)}


def fit_local(cases, signed):
    per_cell = source.incumbent.previous.per_cell
    bank = {o: local_design(c) for o, c in cases.items()}
    frames = {}
    for o, c in cases.items():
        y = c.window.truth
        p = c.probability
        night = (c.window.snapshot["phase"] == 7)[:, None]
        t = np.arange(len(y))
        variations = [y, .96 * y, 1.04 * y, y * (1 - .14 * night),
                      y[np.clip(t - 2, 0, len(y) - 1)], y[np.clip(t + 2, 0, len(y) - 1)]]
        frames[o] = p, variations, np.array([per_cell(v, p) for v in variations])
    gains, pairs = [], []
    positive = (.07, .15, .25, .38)
    weight_options = (*positive, *(-x for x in positive)) if signed else positive
    for name in next(iter(bank.values())):
        for amount in weight_options:
            pairs.append((name, amount))
            gains.append([1 - np.array([per_cell(v, p + amount * bank[o][name]) for v in variations]) / baseline
                          for o, (p, variations, baseline) in frames.items()])
    g = np.asarray(gains)
    nominal, scenarios = g[:, :, 0], g[:, :, 1:]
    weights = np.array([.14, .50, .12, .12, .12])
    eligible = (nominal >= -1e-12).all(axis=(1, 3))
    stress_min = (scenarios @ weights).min(axis=(1, 2))
    stress_rate = (scenarios >= -1e-12).mean(axis=(1, 2, 4))
    eligible &= (stress_min >= -.0018) & (stress_rate >= .69)
    candidate_score = .70 * (nominal @ weights).min(axis=1) + .30 * (nominal @ weights).mean(axis=1) + .65 * stress_min
    candidate_score = np.where(eligible & (candidate_score > 1e-5), candidate_score, -np.inf)
    rules = {str(i): {"head": pairs[k][0], "weight": pairs[k][1]} for i, k in enumerate(candidate_score.argmax(axis=0))
             if np.isfinite(candidate_score[k, i])}
    fitting = {base.label(o): compare(c, local_predict(c, rules)) for o, c in cases.items()}
    rmse = np.array([row["vs_probability"]["error_change_pct"]["RMSE"] for row in fitting.values()]) / 100
    return {"eligible": all(row["passes"] for row in fitting.values()), "signed": signed, "rules": rules,
            "fitting": fitting, "objective": float(rmse.max() + .30 * rmse.mean()), "status": f"{len(rules)} active Cells"}


def select(path, stage):
    if path.exists():
        raise FileExistsError(path)
    locks = source_locks()
    history, _ = source.incumbent.load((base.EARLY, *base.DEV))
    cases = {o: assemble(history[o], history, locks) for o in base.DEV}
    if stage == "local-select":
        arms = {name: fit_local(cases, signed) for name, signed in (("local_positive", False), ("local_signed", True))}
    else:
        options = SCENARIO_ARMS if stage == "scenario-select" else ARMS
        arms = {name: fit(cases, supported, signed) for name, supported, signed in options}
    order = sorted((name for name, a in arms.items() if a["eligible"]), key=lambda name: arms[name]["objective"])
    base.write_json(path, {"method_sha256": method_hash(locks), "selected_order_before_1439": order,
                          "fitting_origins": [861, 1150], "validation_origin": 1439,
                          "band": list(BAND), "arms": arms})
    for name, a in arms.items():
        print(name, a["eligible"], a["status"], a["objective"],
              {o: [round(v, 6) for v in row["vs_probability"]["error_change_pct"].values()]
               for o, row in a["fitting"].items()})
    print("Frozen", order, base.phase.digest(path))


def evaluate(path):
    locks = source_locks()
    lock = base.read_json(path)
    if lock["method_sha256"] != method_hash(locks):
        raise ValueError("Method changed since freeze")
    history, _ = source.incumbent.load((base.EARLY, *base.ORIGINS))
    cases = {o: assemble(history[o], history, locks) for o in base.ORIGINS}
    y = np.concatenate([c.window.truth for c in cases.values()])
    incumbent = np.concatenate([c.window.incumbent for c in cases.values()])
    probability = np.concatenate([c.probability for c in cases.values()])
    trials = {}
    for name, a in lock["arms"].items():
        p = {o: forecast(c, a) for o, c in cases.items()}
        changes = {base.label(o): compare(c, p[o]) for o, c in cases.items()}
        for o in base.DEV:
            if changes[base.label(o)] != a["fitting"][base.label(o)]:
                raise ValueError("Frozen fit scores differ")
        pooled = np.concatenate(list(p.values()))
        trials[name] = {"passes_each_window": all(row["passes"] for row in changes.values()), "windows": changes,
                        "pooled_vs_probability": base.change(y, probability, pooled),
                        "pooled_vs_incumbent": base.change(y, incumbent, pooled)}
        print(name, trials[name]["passes_each_window"],
              {o: [round(v, 6) for v in row["vs_probability"]["error_change_pct"].values()]
               for o, row in changes.items()})
        print("1439 vs released", changes["1439"]["vs_incumbent"]["error_change_pct"])
        print("pooled", trials[name]["pooled_vs_probability"]["new"], trials[name]["pooled_vs_probability"]["error_change_pct"])
    chosen = next((name for name in lock["selected_order_before_1439"] if trials[name]["passes_each_window"]), None)
    report = {"selection_sha256": base.phase.digest(path), "official_second_guarded": base.keyed(source.incumbent.SECOND),
              "official_records": base.keyed(source.incumbent.RECORD), "official_source": OFFICIAL,
              "release": chosen or "incumbent", "arms": trials, "formal": None}
    if chosen is not None:
        final, template = source.incumbent.load((base.FINAL,))
        c = assemble(final[base.FINAL], history, locks)
        a = lock["arms"][chosen]
        p = forecast(c, a)
        file = path.parent / CSV
        pd.DataFrame(p, index=template.index, columns=template.columns).to_csv(file, lineterminator="\n", float_format="%.12f")
        back = pd.read_csv(file, index_col=0)
        if back.shape != (289, 30) or not back.index.equals(template.index) or not back.columns.equals(template.columns):
            raise ValueError("Invalid formal CSV axes")
        np.testing.assert_allclose(back.to_numpy(), p, rtol=1e-14, atol=1e-9)
        report["formal"] = {"file": file.name, "sha256": base.phase.digest(file), "original_origin": 1728,
                            "weekday_input_rows": base.FINAL, "rows": 289, "csv_columns": 31,
                            "midband_changed_points": int(np.count_nonzero(p != c.probability)), "scored": False}
    base.write_json(path.parent / "evaluation.json", report)
    print("Release", report["release"], report["formal"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "local-select", "scenario-select", "evaluate"))
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "selection.json"
    if args.stage == "evaluate":
        evaluate(path)
    else:
        select(path, args.stage)


if __name__ == "__main__":
    main()
