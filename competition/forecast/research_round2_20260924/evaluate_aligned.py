"""Predeclared tune -> ONE frozen confirmation -> descriptive audit.

The reference is a newly inferred aligned Chronos/TimesFM system. This is not a
claim that the old calendar-cache submission has been externally validated.
No subcommand can replace a submission or select a second candidate on confirm.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from common import METRICS, accept_candidate, load_cell217, relative_mean, score_flat
from aligned_gpu import sha
from retrieval_pilot import forecast as retrieval_forecast

EXPERIMENTS = ("timesfm_symmetric", "timesfm_grouped", "chronos_cross", "retrieval_mix25")
HORIZON = 289


class AlignedCache:
    def __init__(self, path, train, cols, data_dir):
        self.path = Path(path)
        self.train = train
        self.cols = cols
        self.data_sha = sha(Path(data_dir) / "cell_217_train.csv")
        self.used = {}
        self.signatures = {}

    def read(self, model, mode, origin):
        stem = self.path / f"{model}_{mode}_{origin}"
        meta_path = stem.with_suffix(".json")
        pred_path = stem.with_suffix(".npz")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["schema"] != "aligned_289_v1" or meta["horizon"] != 289 or meta["origin_index"] != origin:
            raise ValueError(f"wrong fold metadata: {stem}")
        if meta["model"] != model or meta["mode"] != mode or meta["columns"] != self.cols:
            raise ValueError(f"wrong model or column mapping: {stem}")
        if meta["origin"] != str(self.train.timestamp.iloc[origin]) or meta["data_sha256"] != self.data_sha:
            raise ValueError(f"wrong data or origin: {stem}")
        if sha(pred_path) != meta["prediction_sha256"]:
            raise ValueError(f"changed prediction file: {stem}")
        signature = {k: meta[k] for k in ["checkpoint_files", "runtime_source_sha256", "packages", "script_sha256", "helpers_sha256"]}
        if model in self.signatures and self.signatures[model] != signature:
            raise ValueError(f"checkpoint, package or source changed within comparison: {stem}")
        self.signatures[model] = signature
        settings = meta["settings"]
        if model == "chronos" and settings["cross_learning"] != (mode == "cross"):
            raise ValueError("cross_learning metadata mismatch")
        if model == "timesfm" and settings["use_symmetric_averaging"] != (mode == "symmetric"):
            raise ValueError("symmetric averaging metadata mismatch")
        # Freeze both numerical outputs and inference provenance.
        self.used[str(pred_path.resolve())] = sha(pred_path)
        self.used[str(meta_path.resolve())] = sha(meta_path)
        with np.load(pred_path, allow_pickle=False) as pack:
            p = [pack[q] for q in ["q40", "q50"]]
        if any(x.shape != (289, 217) or not np.isfinite(x).all() or (x < 0).any() for x in p):
            raise ValueError(f"bad predictions: {stem}")
        return 0.5 * (p[0] + p[1])

    def raw_base(self, origin):
        return 0.5 * (self.read("chronos", "base", origin) + self.read("timesfm", "base", origin))


def calibrated_baseline(cache, values, origin):
    # Latest-origin prediction wins for duplicated historical target timestamps.
    by_timestamp = {}
    for past in [288, 576, 864, 1152]:
        if past >= origin:
            break
        p = cache.raw_base(past)
        for h in range(289):
            timestamp_index = past + h
            if timestamp_index < origin:
                by_timestamp[timestamp_index] = np.log(np.maximum(values[timestamp_index], 1.0)) - np.log(np.maximum(p[h], 1.0))
    correction = np.zeros(288)
    for clock in range(288):
        parts = [r for t, r in by_timestamp.items() if t % 288 == clock]
        if parts:
            correction[clock] = 0.5 * np.median(np.concatenate(parts))
    factor = np.exp(correction[np.arange(origin, origin + 289) % 288])[:, None]
    return cache.raw_base(origin) * factor, factor, len(by_timestamp)


def candidate_prediction(name, cache, values, origin, base, factor):
    if name == "retrieval_mix25":
        plan = json.loads((HERE / "retrieval_plan.json").read_text(encoding="utf-8"))
        _, retrieved, _ = retrieval_forecast(values[:origin], plan)
        return 0.75 * base + 0.25 * retrieved
    if name == "chronos_cross":
        raw = 0.5 * (cache.read("chronos", "cross", origin) + cache.read("timesfm", "base", origin))
    else:
        mode = name.removeprefix("timesfm_")
        raw = 0.5 * (cache.read("chronos", "base", origin) + cache.read("timesfm", mode, origin))
    # The residual calibration is held fixed to isolate the changed inference mechanism.
    return raw * factor


def ensure_unchanged(frozen):
    for path, expected in frozen["hashes"].items():
        if sha(path) != expected:
            raise ValueError(f"frozen input changed: {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["tune", "confirm", "audit"])
    p.add_argument("--cache", type=Path, default=HERE / "aligned_cache")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--output-dir", type=Path, default=HERE / "aligned_evaluation")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = args.output_dir / "frozen.json"
    output = args.output_dir / f"{args.stage}.json"
    if output.exists():
        raise FileExistsError(f"stage already recorded: {output}")
    if args.stage == "tune":
        if frozen_path.exists():
            raise FileExistsError("candidate already frozen")
        chosen, experiments, origin = None, EXPERIMENTS, 576
    else:
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        ensure_unchanged(frozen)
        chosen = frozen["chosen"]
        if chosen is None:
            raise RuntimeError("no candidate passed tune; confirmation is closed")
        if args.stage == "audit":
            confirmation = json.loads((args.output_dir / "confirm.json").read_text(encoding="utf-8"))
            ensure_unchanged(confirmation)
            if confirmation["chosen"] != chosen or not confirmation["rows"][0]["passes_gate"]:
                raise RuntimeError("confirmation failed; no alternative candidate or audit is allowed")
        experiments = [chosen]
        origin = {"confirm": 864, "audit": 1152}[args.stage]
    train, _, cols, values = load_cell217(args.data_dir)
    cache = AlignedCache(args.cache, train, cols, args.data_dir)
    base, factor, calibration_rows = calibrated_baseline(cache, values, origin)
    actual = values[origin:origin + 289]
    ref = score_flat(actual, base)
    rows = []
    for name in experiments:
        pred = candidate_prediction(name, cache, values, origin, base, factor)
        score = score_flat(actual, pred)
        rows.append({"name": name, "score": score, "relative_mean": relative_mean(score, ref),
                     "wins": sum(score[m] < ref[m] for m in METRICS), "passes_gate": bool(accept_candidate(score, ref))})
    static_hashes = {str(path.resolve()): sha(path) for path in [Path(__file__), HERE / "retrieval_pilot.py", HERE / "retrieval_plan.json", ROOT / "common.py"]}
    hashes = {**static_hashes, **cache.used}
    if args.stage == "tune":
        rows.sort(key=lambda row: (row["relative_mean"], row["name"]))
        eligible = [row for row in rows if row["passes_gate"]]
        chosen = eligible[0]["name"] if eligible else None
        frozen = {"chosen": chosen, "experiments": list(EXPERIMENTS), "selection_origin": origin,
                  "hashes": hashes, "confirmation_candidate_count": int(chosen is not None)}
        frozen_path.write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")
    report = {"stage": args.stage, "origin": origin, "chosen": chosen, "reference": ref, "rows": rows,
              "calibration_unique_timestamps": calibration_rows, "adopted": False,
              "hashes": hashes, "purpose": "internal aligned evaluation; no automatic submission change"}
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["stage", "chosen", "reference", "rows"]}), flush=True)


if __name__ == "__main__":
    main()
