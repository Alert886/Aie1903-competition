"""Limited cell-cluster seasonal experts (KMeans on log mean/std), small-alpha fuse onto G."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

import round_common as rc
from fuse_alpha import fuse_track

ROOT = Path(__file__).resolve().parent
K = 4


def _cluster_labels(history: np.ndarray) -> np.ndarray:
    log = np.log1p(history)
    feats = np.stack([log.mean(0), log.std(0), np.percentile(log, 90, axis=0)], axis=1)
    km = KMeans(n_clusters=K, random_state=42, n_init=10)
    return km.fit_predict(feats)


def cluster_seasonal_expert(origin: int) -> np.ndarray:
    out = ROOT / f"runs/clusters/k{K}/{origin}.npy"
    if out.exists():
        return np.load(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = rc.Data()
    hist = data.values[:origin]
    labels = _cluster_labels(hist)
    # per-cluster geometric seasonal, then map back to cells
    base = rc.seasonal_geometric(hist, origin)
    expert = base.copy()
    for k in range(K):
        cells = np.where(labels == k)[0]
        if len(cells) == 0:
            continue
        # cluster-level series = mean of member cells
        series = hist[:, cells].mean(axis=1, keepdims=True)
        # seasonal on 1-d then broadcast with cell scale
        seas = rc.seasonal_geometric(series, origin)[:, 0]
        scale = hist[-rc.PERIOD :, cells].mean(0) / max(hist[-rc.PERIOD :, cells].mean(), 1e-6)
        # blend cluster curve with cell seasonal
        for j, c in enumerate(cells):
            expert[:, c] = 0.5 * base[:, c] + 0.5 * seas * scale[j]
    expert = np.maximum(expert, 0)
    np.save(out, expert)
    rc.write(out.with_suffix(".json"), {"origin": origin, "k": K, "counts": [int((labels == i).sum()) for i in range(K)]})
    print("CLUSTER_EXPERT", origin, flush=True)
    return expert


def run():
    for origin in rc.DEV:
        cluster_seasonal_expert(origin)

    def loader(name, origin):
        return np.load(ROOT / f"runs/clusters/k{K}/{origin}.npy")

    return fuse_track("clusters", loader, [f"cluster_seasonal_k{K}"])


if __name__ == "__main__":
    run()
