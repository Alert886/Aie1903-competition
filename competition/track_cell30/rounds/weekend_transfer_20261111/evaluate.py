"""Select weekend forecasts on two development blocks, then score the reserved block."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
PREPARED = HERE / "prepared_v3"
TRAINED = HERE / "trained_v3"
RESULTS = HERE / "results_v3"
TRAINER = HERE / "train_gpu.py"
DEV = ("dev_early", "dev_midday")
CHECKS = ("holdout_night", "861", "1150", "1439")
KEYS = ("MAE", "RMSE", "MAPE", "masked_low", "masked_high")
TRACKS = {"cell30": (3e5, 1e6), "grid273": (1e4, 1e5)}
DATA_ROOT = HERE.parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def scores(y, p, thresholds):
    e = abs(p - y)
    masks = (y > 0, y >= thresholds[0], y >= thresholds[1])
    return np.array([e.mean(), np.sqrt(np.mean(e ** 2)), *[100 * np.mean(e[m] / y[m]) for m in masks]])


def load(case, track):
    environment = json.loads((TRAINED / "environment.json").read_text(encoding="utf-8"))
    if environment["script_sha256"] != sha(TRAINER):
        raise ValueError("Training executable changed since fitting")
    if "model_definition_sha256" in environment and environment["model_definition_sha256"] != sha(HERE / "train_gpu.py"):
        raise ValueError("Shared model definition changed since fitting")
    metadata = json.loads((PREPARED / f"{case}.json").read_text(encoding="utf-8"))
    if metadata["source_sha256"] != sha(HERE / "prepare.py") or metadata["prepared_sha256"] != sha(PREPARED / f"{case}.npz"):
        raise ValueError("Prepared data or preparation source changed")
    with np.load(PREPARED / f"{case}.npz", allow_pickle=False) as d:
        ref = d[f"{track}_future_ref"].astype(float)
        med = d[f"{track}_future_median"].astype(float)
        anchor = d[f"{track}_future_anchor"].astype(float)
        truth = d[f"{track}_future_y"].astype(float)
    experts = [med, ref * anchor]
    names = ["weekday_median", "sunday_other_hours_anchor"]
    seeds = {}
    for method in ("linear", "mlp"):
        predictions = []
        for seed in (1903, 42):
            file = TRAINED / f"{case}_{method}_s{seed}.npz"
            info = json.loads(file.with_suffix(".json").read_text(encoding="utf-8"))
            if info["input_sha256"] != sha(PREPARED / f"{case}.npz") or info["forecast_sha256"] != sha(file):
                raise ValueError("Training input or forecast identity changed")
            with np.load(file, allow_pickle=False) as p:
                current = p[track].astype(float)
            predictions.append(current)
            seeds[f"{method}_{seed}"] = current
        ensemble = np.mean(predictions, axis=0)
        experts.extend(ensemble)
        names.extend(f"{method}_{k}" for k in KEYS)
    return {"reference": ref, "truth": truth, "experts": np.array(experts), "names": names, "seeds": seeds}


def bands(ref, track, gated):
    if not gated:
        return np.ones((1, *ref.shape))
    lo, hi = TRACKS[track]
    ramp1 = np.clip((ref / lo - .7) / .6, 0., 1.)
    ramp2 = np.clip((ref / hi - .7) / .6, 0., 1.)
    return np.stack((1 - ramp1, ramp1 - ramp2, ramp2))


def matrix(d, track, gated):
    reference, experts = d["reference"], d["experts"]
    g = bands(reference, track, gated)
    columns = (g[:, None] * (experts - reference)).reshape(-1, reference.size).T
    return columns


class Risk:
    def __init__(self, d, track, gated):
        self.y = d["truth"].ravel()
        self.old = d["reference"].ravel() - self.y
        self.columns = matrix(d, track, gated)
        self.thresholds = TRACKS[track]
        controls = [d["reference"], *d["experts"][:2]]
        self.reference = np.min([scores(d["truth"], p, self.thresholds) for p in controls], axis=0)
        self.weights = np.zeros((4, len(self.y)))
        self.weights[0] = 1 / (len(self.y) * self.reference[0])
        for k, mask in enumerate((self.y > 0, self.y >= self.thresholds[0], self.y >= self.thresholds[1]), 1):
            self.weights[k, mask] = 100 / (mask.sum() * self.reference[k + 1] * self.y[mask])
        self.cache = None

    def calculate(self, x):
        if self.cache is not None and np.array_equal(x, self.cache[0]):
            return self.cache[1:]
        e = self.old + self.columns @ x
        rms = np.sqrt(np.mean(e ** 2))
        value = np.insert(self.weights @ abs(e), 1, rms / self.reference[1])
        grad = np.insert((self.weights * np.sign(e)) @ self.columns, 1,
                         e @ self.columns / (len(e) * rms * self.reference[1]), axis=0)
        self.cache = x.copy(), value, grad
        return value, grad


def fit(data, track, gated):
    risks = [Risk(d, track, gated) for d in data.values()]
    n = risks[0].columns.shape[1]
    groups = 3 if gated else 1
    count = n // groups

    def objective(x):
        return x[-1] + .15 * np.mean([r.calculate(x[:-1])[0].mean() for r in risks])

    def jac(x):
        return np.r_[.15 * np.mean([r.calculate(x[:-1])[1].mean(axis=0) for r in risks], axis=0), 1.]

    def inequality(x):
        return np.r_[1 - x[:-1].reshape(groups, count).sum(axis=1),
                     *[x[-1] - r.calculate(x[:-1])[0] for r in risks]]

    def inequality_jac(x):
        sums = np.zeros((groups, n + 1))
        for k in range(groups):
            sums[k, k * count:(k + 1) * count] = -1
        return np.vstack((sums, *[np.c_[-r.calculate(x[:-1])[1], np.ones(5)] for r in risks]))

    result = minimize(objective, np.r_[np.zeros(n), 1.1], jac=jac, method="SLSQP",
                      bounds=[(0., 1.)] * n + [(0., 5.)],
                      constraints={"type": "ineq", "fun": inequality, "jac": inequality_jac},
                      options={"maxiter": 500, "ftol": 1e-11})
    ratios = {case: dict(zip(KEYS, risk.calculate(result.x[:-1])[0].tolist()))
              for case, risk in zip(data, risks)}
    return {"gated": gated, "weights": result.x[:-1].tolist(), "objective": float(result.fun),
            "success": bool(result.success and inequality(result.x).min() >= -1e-7),
            "status": str(result.message), "development_ratios_vs_control_envelope": ratios,
            "dev_five_percent": bool(all(max(v.values()) <= .95 for v in ratios.values()))}


def fingerprint():
    inputs = {p.name: sha(p) for p in PREPARED.glob("*.npz")}
    forecasts = {p.name: sha(p) for p in TRAINED.glob("*.npz")}
    if len(inputs) != 7 or len(forecasts) != 28:
        raise ValueError("The matched experiment is not yet complete")
    return {"prepare": sha(HERE / "prepare.py"), "trainer": sha(TRAINER), "model_definition": sha(HERE / "train_gpu.py"),
            "evaluator": sha(Path(__file__)), "environment": sha(TRAINED / "environment.json"),
            "prepared_inputs": inputs, "trained_forecasts": forecasts}


def strong_references(track, origin, y):
    if track == "grid273":
        file = DATA_ROOT / "track_grid273/rounds/weighted_r70_20261109/teammate_aligned.npz"
        if sha(file) != "9ce458813de45c09224b6525108d78b10ee1be1451045aa7b472d0f42f6f9489":
            raise ValueError("Historical Grid reference cache changed")
        with np.load(file, allow_pickle=False) as bank:
            predictions = {name: bank[f"{origin}_{name}"].astype(float)
                           for name in ("R70", "GPU1", "V2", "V3", "V4", "V5", "R8", "V12")}
    else:
        sys.path.insert(0, str(HERE.parent / "probability_night_peak_weekday_20261109"))
        import peak
        original_to_weekday = {v: k for k, v in peak.base.phase.ALIGNED_CELL30.items()}
        history, _ = peak.flow.incumbent.load((peak.base.EARLY, *peak.base.ORIGINS))
        w = history[original_to_weekday[origin]]
        np.testing.assert_array_equal(w.truth, y)
        c = peak.assemble(w, history, peak.baseline_lock())
        frozen = peak.base.read_json(peak.HERE / "results/guarded/selection.json")["arms"]["guarded_joint"]
        predictions = {"published_guarded_joint": peak.predict(c, peak.bank(c, frozen["section"]), frozen["weights"])}
        for name, frames in peak.base.reference_predictions().items():
            predictions[name] = frames[w.origin]
    details = {name: dict(zip(KEYS, scores(y, p, TRACKS[track]).tolist())) for name, p in predictions.items()}
    envelope = np.min([list(row.values()) for row in details.values()], axis=0)
    return details, envelope


def select():
    path = RESULTS / "selection.json"
    if path.exists():
        raise FileExistsError(path)
    choices = {}
    for track in TRACKS:
        data = {case: load(case, track) for case in DEV}
        arms = {name: fit(data, track, gated) for name, gated in (("global", False), ("flow_gated", True))}
        eligible = [k for k, a in arms.items() if a["success"] and a["dev_five_percent"]]
        valid = eligible or [k for k, a in arms.items() if a["success"]]
        picked = min(valid, key=lambda k: arms[k]["objective"], default=None)
        choices[track] = {"chosen": picked, "arms": arms, "experts": next(iter(data.values()))["names"]}
        for name, arm in arms.items():
            print(track, name, arm["status"], arm["dev_five_percent"], arm["development_ratios_vs_control_envelope"])
    write(path, {"fingerprint": fingerprint(), "development": DEV, "reserved": "holdout_night",
                 "tracks": choices})


def evaluate():
    path = RESULTS / "selection.json"
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock["fingerprint"] != fingerprint():
        raise ValueError("Frozen experiment changed")
    report = {}
    for track, choice in lock["tracks"].items():
        name = choice["chosen"]
        if name is None:
            report[track] = {"release": False, "reason": "No valid development fit"}
            continue
        arm = choice["arms"][name]
        x = np.asarray(arm["weights"])
        details = {}
        cases = CHECKS if arm["dev_five_percent"] else tuple(case for case in CHECKS if case != "holdout_night")
        for case in cases:
            d = load(case, track)
            pred = d["reference"] + (matrix(d, track, arm["gated"]) @ x).reshape(d["reference"].shape)
            if not np.isfinite(pred).all() or (pred < -1e-6).any():
                raise ValueError("Invalid ensemble output")
            risk = Risk(d, track, arm["gated"])
            ratio = risk.calculate(x)[0]
            details[case] = {"scores": dict(zip(KEYS, scores(d["truth"], pred, TRACKS[track]).tolist())),
                             "ratio_vs_control_envelope": dict(zip(KEYS, ratio.tolist())),
                             "five_percent": bool(np.all(ratio <= .95)), "all_improve": bool(np.all(ratio < 1.))}
            if case != "holdout_night":
                strong, envelope = strong_references(track, int(case), d["truth"])
                ratios = scores(d["truth"], pred, TRACKS[track]) / envelope
                details[case]["strong_historical_references"] = strong
                details[case]["ratio_vs_strong_envelope"] = dict(zip(KEYS, ratios.tolist()))
                details[case]["all_improve_strong"] = bool(np.all(ratios < 1.))
            print(track, case, details[case])
        approved = (arm["dev_five_percent"] and details["holdout_night"]["five_percent"]
                    and all(details[case]["all_improve_strong"] for case in CHECKS if case != "holdout_night"))
        report[track] = {"chosen": name, "internal_gate_passed": approved, "checks": details,
                         "reserved_block_scored": arm["dev_five_percent"],
                         "official_target_verified": False, "formal": None}
        if approved:
            d = load("1728", track)
            p = d["reference"] + (matrix(d, track, arm["gated"]) @ x).reshape(d["reference"].shape)
            template = DATA_ROOT / ("portal_routes_20261031/data/cell30/cell_30_test.csv" if track == "cell30"
                                    else "portal_routes_20261031/data/grid273/grid_test.csv")
            frame = pd.read_csv(template, index_col=0)
            if p.shape != frame.shape or not np.isfinite(p).all() or (p < -1e-6).any():
                raise ValueError("Invalid final forecast")
            frame.iloc[:, :] = np.maximum(p, 0.)
            file = RESULTS / f"{track}_WEEKEND_TRANSFER_TEST_1728.csv"
            frame.to_csv(file, float_format="%.12f", lineterminator="\n")
            back = pd.read_csv(file, index_col=0)
            assert back.index.equals(frame.index) and back.columns.equals(frame.columns)
            np.testing.assert_allclose(back.to_numpy(), np.maximum(p, 0.), rtol=1e-14, atol=1e-9)
            report[track]["formal"] = {"file": file.name, "sha256": sha(file), "rows": len(frame),
                                        "scored": False, "original_origin": 1728}
    write(RESULTS / "evaluation.json", {"selection_sha256": sha(path), "tracks": report})


def main():
    global TRAINED, RESULTS, TRAINER
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    parser.add_argument("--trained", type=Path, default=TRAINED)
    parser.add_argument("--trainer", type=Path, default=TRAINER)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    TRAINED, RESULTS, TRAINER = args.trained, args.output, args.trainer
    RESULTS.mkdir(parents=True, exist_ok=True)
    (select if args.stage == "select" else evaluate)()


if __name__ == "__main__":
    main()
