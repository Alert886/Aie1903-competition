"""Cheap base experts used by gated / block / cluster tracks (prefix-safe)."""
from __future__ import annotations

import numpy as np

import round_common as rc


def seasonal_expert(origin: int) -> np.ndarray:
    data = rc.Data()
    return rc.seasonal_geometric(data.values[:origin], origin)


def ct_or_seasonal(origin: int) -> np.ndarray:
    data = rc.Data()
    return rc.raw_anchor(data.values[:origin], origin)


def hour_of_horizon(origin: int) -> np.ndarray:
    # competition train ends 2024-11-30 23:00 style; use absolute index phase
    # 5-min steps → hour in [0,24)
    idx = origin + np.arange(rc.HORIZON)
    return ((idx % rc.PERIOD) * 5 / 60.0) % 24.0


def traffic_level_from_g(g: np.ndarray) -> np.ndarray:
    """Per-step mean predicted level across cells; shape (289,)."""
    return g.mean(axis=1)
