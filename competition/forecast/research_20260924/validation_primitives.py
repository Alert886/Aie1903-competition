"""Reviewable replacements for validation helpers; original code is untouched.

python forecast/research_20260924/validation_primitives.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

PERIOD = 288
METRICS = ["MAE", "RMSE", "MAPE", "M3", "M6"]


def observed_history_cube(values, target_index, origin):
    """Recent-first, available same-clock observations, including lag-576 fallback.

    The first axis means most recent AVAILABLE day, not always physical lag-288.
    A forecasting feature called lag288 should additionally record its actual age.
    """
    values = np.asarray(values)
    target_index = np.asarray(target_index, dtype=int)
    if not 0 < origin <= len(values) or not len(target_index):
        raise ValueError("invalid origin or empty targets")
    sources = []
    for target in target_index:
        indexes = np.arange(int(target) - PERIOD, -1, -PERIOD, dtype=int)
        sources.append(indexes[indexes < origin])
    max_lag = max(map(len, sources), default=0)
    if max_lag == 0:
        raise ValueError("no observed same-clock history")
    cube = np.full((max_lag, len(target_index), values.shape[1]), np.nan)
    for i, indexes in enumerate(sources):
        cube[:len(indexes), i] = values[indexes]
    return cube


def normalized_mean(score, reference):
    a = np.array([score[m] for m in METRICS], dtype=float)
    b = np.array([reference[m] for m in METRICS], dtype=float)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (b <= 0).any():
        raise ValueError("metrics must be finite and reference metrics positive")
    return float(np.mean(a / b))


def accept(score, reference, min_relative_gain=0.0, max_relative_regression=.02):
    return (normalized_mean(score, reference) < 1 - min_relative_gain
            and sum(score[m] < reference[m] for m in METRICS) >= 3
            and max(score[m] / reference[m] for m in METRICS) <= 1 + max_relative_regression)


def load_namespaced(paths):
    result = {}
    for path in paths:
        path = Path(path)
        with np.load(path, allow_pickle=False) as pack:
            for key in pack.files:
                day, sep, suffix = key.partition("__")
                if not sep:
                    raise ValueError(f"unrecognized key {key}")
                name = f"{day}__{path.stem}__{suffix}"
                if name in result:
                    raise ValueError(f"duplicate cache key {name}")
                result[name] = pack[key]
    return result


def exact_origins(timestamps):
    """Only full 289-step windows whose first timestamp is 23:00."""
    stamps = pd.DatetimeIndex(timestamps)
    out = []
    for start in ("2024-12-01 23:00", "2024-12-02 23:00", "2024-12-03 23:00", "2024-12-04 23:00"):
        origin = int(stamps.get_indexer([pd.Timestamp(start)])[0])
        assert origin >= PERIOD and origin + 289 <= len(stamps)
        index = np.arange(origin, origin + 289)
        out.append({"origin_index": origin, "origin": str(stamps[origin]), "horizon": 289,
                    "label_end": str(stamps[index[-1]]), "context_points": origin})
    return out


def self_check():
    # Last horizon position must skip the unobserved lag-288 and use lag-576.
    history = np.arange(1, 1729, dtype=float)[:, None]
    target_index = np.arange(1728, 2017)
    cube = observed_history_cube(history, target_index, 1728)
    assert cube.shape == (6, 289, 1)
    assert np.isfinite(cube).all()
    assert cube[0, 0, 0] == history[1440, 0]
    assert cube[0, 288, 0] == history[1440, 0]
    assert cube[-1, 0, 0] == history[0, 0]
    # Future labels in a larger input array must not influence available history.
    poisoned = np.vstack([history, np.full((500, 1), 1e30)])
    np.testing.assert_array_equal(cube, observed_history_cube(poisoned, target_index, 1728))
    ref = dict.fromkeys(METRICS, 10.)
    assert normalized_mean(ref, ref) == 1.
    assert accept(dict.fromkeys(METRICS, 9.99), ref)
    assert not accept({**dict.fromkeys(METRICS, 9.), "RMSE": 11.}, ref)
    assert not accept(ref, ref)
    root = Path(__file__).resolve().parents[1]
    pack = load_namespaced([root / "results" / "chronos_cov.npz", root / "results" / "timesfm_short.npz"])
    assert len(pack) == 40
    assert "2024-12-04__chronos_cov__w864__q50" in pack
    assert "2024-12-04__timesfm_short__w864__q50" in pack
    train = pd.read_csv(root / "data" / "cell_217_train.csv", parse_dates=["timestamp"])
    protocol = {"origins": exact_origins(train.timestamp),
                "warning": "Adjacent 289-step windows started 288 steps apart overlap by one label. Residual fitting must keep only timestamps strictly before the current origin. These historical dates are already explored, not fresh holdouts."}
    (Path(__file__).parent / "aligned_origin_plan.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("PASS: 289-step fallback, all 6 historical days, no future-label use, metric gate, cache namespaces, aligned origins")


if __name__ == "__main__":
    self_check()
