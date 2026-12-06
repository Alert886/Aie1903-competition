"""Audit the LIVE Cursor helpers, without rewriting any predictions or summaries."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import common as c
from build_cpu_preds import design
from dump_round2 import known_lag


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    train, test, cols, values = c.load_cell217(ROOT / "data")
    stamps = pd.DatetimeIndex(train.timestamp)
    assert stamps.is_unique and stamps.is_monotonic_increasing
    assert (np.diff(stamps.as_unit("ns").asi8) == pd.Timedelta(minutes=5).value).all()
    target = np.arange(len(values), len(values) + len(test))
    actual = c.history_cube(values, target, len(values))
    expected = np.stack([values[k * 288:(k + 1) * 288] for k in range(6)][::-1])
    np.testing.assert_allclose(actual[:, :288], expected)
    np.testing.assert_allclose(actual[:, 288], expected[:, 0])
    poisoned = np.vstack([values, np.full((500, 217), 1e30)])
    np.testing.assert_array_equal(actual, c.history_cube(poisoned, target, len(values)))
    ages = c.history_lag_steps(target, len(values))
    assert ages[0, 0] == 288 and ages[0, -1] == 576
    assert actual.shape == (6, 289, 217) and np.isfinite(actual).all()
    x, *_ = design(values, len(values), target)
    xp, *_ = design(poisoned, len(values), target)
    pd.testing.assert_frame_equal(x, xp)
    assert (x.first_lag_days.to_numpy().reshape(289, 217)[-1] == 2).all()
    assert np.isfinite(x.to_numpy()).all()
    lag, steps, known = known_lag(values[:, 0], len(values), 289, len(values))
    np.testing.assert_array_equal(lag, known_lag(poisoned[:, 0], len(values), 289, len(values))[0])
    assert lag[-1] == np.float32(values[1440, 0]) and steps[-1] == 576 and known[-1] == 1

    ref = dict.fromkeys(c.METRICS, 10.0)
    assert c.relative_mean(ref, ref) == 1 and not c.accept_candidate(ref, ref)
    assert c.accept_candidate(dict.fromkeys(c.METRICS, 9.999), ref)
    assert not c.accept_candidate(dict(zip(c.METRICS, [9, 9, 9, 11, 11])), ref)
    assert not c.accept_candidate(dict(zip(c.METRICS, [9, 9, 10, 10, 10])), ref)
    assert not c.accept_candidate(dict(zip(c.METRICS, [9, 9, 9, 9, 10.21])), ref)
    try:
        c.refuse_calendar_adoption()
    except RuntimeError:
        pass
    else:
        raise AssertionError("legacy adoption must be blocked")

    paths = [ROOT / "results" / x for x in ["chronos_cov.npz", "timesfm_short.npz"]]
    namespaced = c.load_namespaced(paths)
    assert len(namespaced) == 40
    assert "2024-12-04__chronos_cov__w864__q50" in namespaced
    assert "2024-12-04__timesfm_short__w864__q50" in namespaced
    try:
        c.load_namespaced([paths[0], paths[0]])
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate input must be rejected")

    with np.load(ROOT / "results/cpu_preds.npz", allow_pickle=False) as pack:
        cache_arrays = len(pack.files)
        assert cache_arrays == 68
        assert all(np.isfinite(pack[k]).all() for k in pack.files)
        np.testing.assert_allclose(pack["test__gmean"], c.reduce_cube(actual, "gmean"))

    windows = c.aligned_origins(stamps)
    assert [w["origin_index"] for w in windows] == [288, 576, 864, 1152]
    scores = []
    for w in windows:
        ix, origin = w["target_index"], w["origin_index"]
        pred = c.reduce_cube(c.history_cube(values[:origin], ix, origin), "gmean")
        score = c.score_flat(values[ix], pred)
        scores.append({"origin": w["origin"], **score})
    disk_scores = json.loads((ROOT / "results/aligned_seasonal.json").read_text(encoding="utf-8"))
    for live, disk in zip(scores, disk_scores, strict=True):
        assert live["origin"] == disk["origin"]
        np.testing.assert_allclose([live[m] for m in c.METRICS], [disk[m] for m in c.METRICS], rtol=1e-12)
    # The source's representation is retained for inspectable comparison.
    candidate_sha = sha(ROOT / "results/cell_217_candidate.csv")
    assert candidate_sha == "98ae32a61b4e54064b23f91c0c268063a6f083533a07983b1348ff5e29f2abbc"
    result = {
        "status": "pass", "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "tested_modules": {name: sha(ROOT / name) for name in ["common.py", "build_cpu_preds.py", "dump_round2.py"]},
        "candidate_sha256": candidate_sha, "cpu_cache_arrays": cache_arrays,
        "namespace_arrays": len(namespaced), "history_shape": list(actual.shape),
        "last_step_lag": int(ages[0, -1]), "aligned_scores_recomputed": scores,
        "aligned_scores_from_cursor": disk_scores,
        "checks": ["live gate", "live history matches independent day blocks", "future poisoning",
                   "live feature design", "known_lag metadata", "namespace duplicate rejection",
                   "all CPU predictions finite", "live seasonal matches rebuilt cache", "candidate unchanged"],
        "scope": "Passing helper tests does not validate legacy selection loops or new foundation-model inference."
    }
    (HERE / "cursor_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["status", "cpu_cache_arrays", "namespace_arrays", "history_shape", "candidate_sha256"]}))


if __name__ == "__main__":
    main()
