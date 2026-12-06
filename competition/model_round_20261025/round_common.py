"""Shared paths, metrics, and gates for the 20261025 new-model round."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HOME = ROOT.parent
SCRATCH = HOME / "lstm_scratch"
sys.path.insert(0, str(SCRATCH))

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("HF_HOME", r"D:\caches\huggingface")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

from lstm_lab.core import Data, METRICS, metrics, sha, write_json, read_json  # noqa: E402

DEV = [720, 864, 1008]
CONFIRM = [576, 1152, 1439]
ALL_SIX = sorted(DEV + CONFIRM)
TRAIN_ORIGINS = ALL_SIX + [1728]
HORIZON = 289
LOOKBACK = 192
PERIOD = 288
GATE_MAX_REGRESS = 1.02
GATE_MEAN_MAX = 0.99999
MATCHED_SHA256 = "43711dc459e0a6ce88a0d4bc5040ad003f4ea8565349f1822056c323538a8d6b"

DATA_CANDIDATES = [
    Path(r"D:\jiahui2\Aie1903-competition\Aie1903-competition\Aie1903-competition-main\competition\lstm_scratch\data"),
    Path(r"D:\jiahui2\Aie1903-competition\Aie1903-competition\Aie1903-competition-main\competition\forecast\data"),
]
MATCHED_CANDIDATES = [
    Path(r"D:\jiahui2\Aie1903-competition\Aie1903-competition\Aie1903-competition-main\competition\model_round_20261024\runs\matched_base"),
    ROOT.parent / "model_round_20261024" / "runs" / "matched_base",
]
OFFICIAL_CSV = HOME / "foundation_subspace_20261020" / "runs" / "final" / "matched_mean_exclude_M6" / "candidate_official.csv"


def write(path, obj):
    write_json(path, obj)


def read(path):
    return read_json(path)


def find_data_dir() -> Path:
    env = os.environ.get("AIE1903_DATA_DIR")
    cands = ([Path(env)] if env else []) + DATA_CANDIDATES
    for path in cands:
        if (path / "cell_217_train.csv").exists() and (path / "cell_217_test.csv").exists():
            return path
    raise FileNotFoundError("cell_217 train/test csv not found")


def find_matched_dir() -> Path:
    for path in MATCHED_CANDIDATES:
        if (path / "720.npy").exists() and (path / "candidate_official.csv").exists():
            return path
    raise FileNotFoundError("matched_mean origin npy not found")


_DATA = None


def dataset() -> Data:
    global _DATA
    if _DATA is None:
        _DATA = Data(find_data_dir())
    return _DATA


def load_matched(origin: int) -> np.ndarray:
    path = find_matched_dir() / f"{origin}.npy"
    arr = np.load(path, allow_pickle=False).astype(np.float64)
    if arr.shape != (HORIZON, 217) or not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError(f"bad matched prediction {path} {arr.shape}")
    return arr


def verify_matched_csv() -> str:
    path = find_matched_dir() / "candidate_official.csv"
    digest = sha(path)
    if digest != MATCHED_SHA256:
        raise AssertionError((digest, MATCHED_SHA256))
    official = sha(OFFICIAL_CSV)
    if official != MATCHED_SHA256:
        raise AssertionError(("official", official, MATCHED_SHA256))
    return digest


def report_vs_reference(y, pred, reference) -> dict:
    score = metrics(y, pred)
    ref = metrics(y, reference)
    ratios = {k: score[k] / ref[k] for k in METRICS}
    mean_ratio = float(np.mean(list(ratios.values())))
    return {
        "metrics": score,
        "reference_metrics": ref,
        "ratios": ratios,
        "mean_gain_percent": float(100 * (1 - mean_ratio)),
        "metric_gain_percent": {k: float(100 * (1 - ratios[k])) for k in METRICS},
        "improved_metrics": int(sum(ratios[k] < 1 for k in METRICS)),
        "mean_ratio": mean_ratio,
        "worst_ratio": float(max(ratios.values())),
    }


def aggregate(folds: list[dict]) -> dict:
    mean_gains = {k: float(np.mean([f["metric_gain_percent"][k] for f in folds])) for k in METRICS}
    mean_ratios = {k: float(np.mean([f["ratios"][k] for f in folds])) for k in METRICS}
    fold_means = [f["mean_gain_percent"] for f in folds]
    improved_folds = int(sum(g > 0 for g in fold_means))
    mean_gain = float(np.mean(fold_means))
    metric_wins = int(sum(mean_gains[k] > 0 for k in METRICS))
    preferred = (
        metric_wins >= 4
        and mean_gain > 0
        and improved_folds >= 2
        and all(mean_ratios[k] <= GATE_MEAN_MAX for k in METRICS)
        and all(f["worst_ratio"] <= GATE_MAX_REGRESS for f in folds)
    )
    return {
        "mean_gain_percent": mean_gain,
        "metric_gain_percent": mean_gains,
        "metric_wins": metric_wins,
        "improved_folds": improved_folds,
        "preferred_four_mean": preferred and metric_wins >= 4,
        "preferred_five_mean": preferred and metric_wins == 5,
        "folds": folds,
    }


def pred_path(track: str, name: str, origin: int) -> Path:
    return ROOT / "runs" / track / name / f"{origin}.npy"


def hour_of_horizon(origin: int) -> np.ndarray:
    idx = origin + np.arange(HORIZON)
    return ((idx % PERIOD) * 5 / 60.0) % 24.0


def cell_columns():
    return [f"Cell_{i:03d}" for i in range(1, 218)]
