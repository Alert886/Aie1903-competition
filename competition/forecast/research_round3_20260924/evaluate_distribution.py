"""Evaluate the single registered distribution action; fail closed between stages."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROUND2 = ROOT / "research_round2_20260924"
sys.path[:0] = [str(ROOT), str(ROUND2)]
from common import METRICS, accept_candidate, load_cell217, relative_mean, score_flat
from aligned_gpu import sha
from evaluate_aligned import calibrated_baseline, ensure_unchanged
from distribution_action import historical_scales, matured_pairs, prediction


class QuantileCache:
    def __init__(self, path, train, cols, data_dir, levels):
        self.path, self.train, self.cols = Path(path), train, cols
        self.data_sha = sha(Path(data_dir) / "cell_217_train.csv")
        self.levels, self.used, self.memory, self.signature = levels, {}, {}, None

    def read(self, origin):
        if origin in self.memory:
            return self.memory[origin]
        path = self.path / f"quantiles_{origin}.npz"
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta["origin"] != origin or meta["horizon"] != 289 or meta["columns"] != self.cols
                or meta["timestamp"] != str(self.train.timestamp.iloc[origin]) or meta["data_sha256"] != self.data_sha
                or meta["sha256"] != sha(path)):
            raise ValueError(f"bad cache provenance: {path}")
        sig = {k: meta[k] for k in ["script_sha256", "fast_io_sha256", "checkpoints", "runtime_sources", "torch", "numpy", "pandas"]}
        if self.signature is not None and self.signature != sig:
            raise ValueError("model or runtime changed across folds")
        self.signature = sig
        with np.load(path, allow_pickle=False) as pack:
            np.testing.assert_array_equal(pack["quantile_levels"], self.levels)
            arrays = [pack["chronos"], pack["timesfm"]]
        if any(a.shape != (289, 217, 9) or not np.isfinite(a).all() or np.any(a < 0) for a in arrays):
            raise ValueError("invalid quantile array")
        for p in [path, meta_path]:
            self.used[str(p.resolve())] = sha(p)
        self.memory[origin] = arrays
        return arrays

    def raw_base(self, origin):
        c, t = self.read(origin)
        return 0.5 * (0.5 * (c[..., 3] + c[..., 4]) + 0.5 * (t[..., 3] + t[..., 4]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["tune", "confirm", "audit"])
    parser.add_argument("--cache", type=Path, default=HERE / "gpu_run1")
    parser.add_argument("--out", type=Path, default=HERE / "distribution_run1")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    output = args.out / f"{args.stage}.json"
    frozen_path = args.out / "frozen.json"
    if output.exists():
        raise FileExistsError(output)
    plan_path = HERE / "distribution_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if args.stage == "tune":
        if frozen_path.exists():
            raise FileExistsError("already frozen")
    else:
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        ensure_unchanged(frozen)
        if frozen["chosen"] is None:
            raise RuntimeError("tune failed; confirmation is closed")
        if args.stage == "audit":
            previous = json.loads((args.out / "confirm.json").read_text(encoding="utf-8"))
            ensure_unchanged(previous)
            if not previous["passes_gate"]:
                raise RuntimeError("confirmation failed; audit is closed")
    origin = plan[args.stage + "_origin"]
    train, _, cols, values = load_cell217(ROOT / "data")
    cache = QuantileCache(args.cache, train, cols, ROOT / "data", plan["quantile_levels"])
    base, factor, n = calibrated_baseline(cache, values, origin)
    hist_y, hist_p, hist_t = matured_pairs(cache, values, origin)
    assert len(hist_t) == n and hist_t.max() < origin
    scales = historical_scales(hist_y, hist_p)
    c, t = cache.read(origin)
    quantiles = 0.5 * (c + t) * factor[..., None]
    start = time.perf_counter()
    pred, action = prediction(quantiles, plan["quantile_levels"], scales, base, plan)
    elapsed = time.perf_counter() - start
    actual = values[origin:origin + 289]
    ref, score = score_flat(actual, base), score_flat(actual, pred)
    passed = bool(accept_candidate(score, ref))
    hashes = {str(p.resolve()): sha(p) for p in [Path(__file__), plan_path, HERE / "distribution_action.py",
               ROOT / "common.py", ROUND2 / "evaluate_aligned.py", ROOT / "data/cell_217_train.csv"]}
    hashes.update(cache.used)
    if args.stage == "tune":
        frozen_path.write_text(json.dumps({"chosen": plan["experiment_id"] if passed else None,
             "confirmation_candidate_count": int(passed), "hashes": hashes}, indent=2), encoding="utf-8")
    prediction_path = args.out / f"{args.stage}_predictions.npz"
    np.savez_compressed(prediction_path, base=base, candidate=pred)
    report = {"stage": args.stage, "origin": origin, "experiment": plan["experiment_id"],
              "reference": ref, "candidate": score, "relative_mean": relative_mean(score, ref),
              "metric_ratios": {m: score[m] / ref[m] for m in METRICS}, "wins": sum(score[m] < ref[m] for m in METRICS),
              "passes_gate": passed, "adopted": False, "historical_scales": scales,
              "calibration_unique_timestamps": n, "last_calibration_target": int(hist_t[-1]),
              "head_seconds": elapsed, "unclipped_action_relative_quantiles": np.quantile(action / np.maximum(base, 1), [0, .1, .5, .9, 1]).tolist(),
              "diagnostic_nominal_coverage": {str(q): float(np.mean(actual <= quantiles[..., k])) for k, q in enumerate(plan["quantile_levels"])},
              "diagnostic_crossing_fraction": float(np.mean(np.any(np.diff(quantiles, axis=-1) < 0, axis=-1))),
              "prediction_sha256": sha(prediction_path), "hashes": hashes}
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["stage", "reference", "candidate", "relative_mean", "wins", "passes_gate", "head_seconds"]}))


if __name__ == "__main__":
    main()
