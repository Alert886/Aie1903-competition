"""Shared helpers for model_round_20261020 (CatBoost / FlowState / ModernTCN)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HOME = ROOT.parent
SCRATCH = HOME / "lstm_scratch"
sys.path.insert(0, str(SCRATCH))
from lstm_lab.core import Data, METRICS, metrics, sha, write_json, read_json  # noqa: E402

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

DEV = [720, 864, 1008]
CONFIRM = [576, 1152, 1439]
ALL_SIX = sorted(DEV + CONFIRM)
ORIGINS = [288, 576, 720, 864, 1008, 1152, 1439, 1728]
HORIZON = 289
PERIOD = 288
ALPHAS = [0.05, 0.10, 0.20]
CALIBRATIONS = [0.995, 1.0, 1.005]
G_DIR = HOME / "temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none"
G_CSV = G_DIR / "candidate_official.csv"
# GitHub recommended baseline for this round
MATCHED_DIR = ROOT / "runs/matched_base"
MATCHED_CSV = MATCHED_DIR / "candidate_official.csv"
MATCHED_SHA256 = "43711dc459e0a6ce88a0d4bc5040ad003f4ea8565349f1822056c323538a8d6b"
REFERENCE = SCRATCH / "runs/main/reference"
GATE_MAX_REGRESS = 1.02
GATE_MEAN_MAX = 0.99999


def write(path, obj):
    write_json(path, obj)


def read(path):
    return read_json(path)


def seasonal_geometric(history: np.ndarray, origin: int) -> np.ndarray:
    history = np.asarray(history, dtype=np.float64)[:origin]
    assert len(history) == origin and origin >= PERIOD
    out = np.empty((HORIZON, history.shape[1]), dtype=np.float64)
    for h in range(HORIZON):
        indexes = np.arange(origin + h - PERIOD, -1, -PERIOD)
        indexes = indexes[indexes < origin]
        assert len(indexes)
        out[h] = np.exp(np.log(history[indexes]).mean(axis=0))
    return out


def seasonal_naive(history: np.ndarray, origin: int) -> np.ndarray:
    history = np.asarray(history, dtype=np.float64)[:origin]
    out = np.empty((HORIZON, history.shape[1]), dtype=np.float64)
    for h in range(HORIZON):
        indexes = np.arange(origin + h - PERIOD, -1, -PERIOD)
        indexes = indexes[indexes < origin]
        out[h] = history[indexes[0]]
    return out


def chronos_timesfm_available() -> bool:
    if not (REFERENCE / "manifest.json").exists():
        return False
    manifest = read(REFERENCE / "manifest.json")
    for origin in ORIGINS:
        for model in ("chronos", "timesfm"):
            name = f"{model}_{origin}.npy"
            path = REFERENCE / name
            if name not in manifest.get("files", {}) or not path.exists():
                return False
            if sha(path) != manifest["files"][name]:
                return False
    return True


def cache_ct(model: str, origin: int) -> np.ndarray:
    manifest = read(REFERENCE / "manifest.json")
    path = REFERENCE / f"{model}_{origin}.npy"
    assert sha(path) == manifest["files"][path.name]
    a = np.load(path, allow_pickle=False)
    assert a.shape == (HORIZON, 217) and np.isfinite(a).all() and (a >= 0).all()
    return a


def anchor_mode() -> str:
    return "chronos_timesfm" if chronos_timesfm_available() else "seasonal_geometric"


def raw_anchor(history: np.ndarray, origin: int, mode: str | None = None) -> np.ndarray:
    mode = mode or anchor_mode()
    if mode == "chronos_timesfm":
        return 0.5 * (cache_ct("chronos", origin) + cache_ct("timesfm", origin))
    return seasonal_geometric(history, origin)


def load_G(origin: int) -> np.ndarray | None:
    npy = G_DIR / f"{origin}.npy"
    if npy.exists():
        a = np.load(npy, allow_pickle=False).astype(np.float64)
        assert a.shape == (HORIZON, 217)
        return a
    if origin == 1728 and G_CSV.exists():
        df = pd.read_csv(G_CSV)
        cols = [f"Cell_{i:03d}" for i in range(1, 218)]
        a = df[cols].to_numpy(dtype=np.float64)
        assert a.shape == (HORIZON, 217) and np.isfinite(a).all() and (a >= 0).all()
        return a
    return None


def load_matched(origin: int) -> np.ndarray:
    """GitHub recommended matched_mean_exclude_M6 predictions."""
    npy = MATCHED_DIR / f"{origin}.npy"
    a = np.load(npy, allow_pickle=False).astype(np.float64)
    assert a.shape == (HORIZON, 217) and np.isfinite(a).all() and (a >= 0).all()
    return a


def verify_matched_csv() -> str:
    assert MATCHED_CSV.exists(), MATCHED_CSV
    digest = sha(MATCHED_CSV)
    assert digest == MATCHED_SHA256, (digest, MATCHED_SHA256)
    return digest


def blend(base: np.ndarray, expert: np.ndarray, alpha: float) -> np.ndarray:
    return np.maximum(base + alpha * (expert - base), 0.0)


def calibrate(base: np.ndarray, factor: float) -> np.ndarray:
    return np.maximum(base * factor, 0.0)


def report_vs_reference(y: np.ndarray, pred: np.ndarray, reference: np.ndarray) -> dict:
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


def fold_gate(row: dict) -> bool:
    return (
        row["improved_metrics"] >= 4
        and row["mean_ratio"] < 1
        and row["worst_ratio"] <= GATE_MAX_REGRESS
    )


def aggregate_dev(folds: list[dict]) -> dict:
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


def file_digest(path: Path) -> str:
    return sha(path)


def source_hashes(paths: list[Path]) -> dict:
    return {str(p.relative_to(HOME)): sha(p) for p in paths}


def status_snapshot() -> dict:
    return {
        "anchor_mode": anchor_mode(),
        "chronos_timesfm_available": chronos_timesfm_available(),
        "g_npy_origins": [o for o in ALL_SIX + [1728] if (G_DIR / f"{o}.npy").exists()],
        "g_csv_available": G_CSV.exists(),
        "matched_origins": [o for o in ALL_SIX + [1728] if (MATCHED_DIR / f"{o}.npy").exists()],
        "matched_csv_sha256": sha(MATCHED_CSV) if MATCHED_CSV.exists() else None,
        "train_data": str(Data().train_path),
        "data_fingerprint": Data().fingerprint,
    }
