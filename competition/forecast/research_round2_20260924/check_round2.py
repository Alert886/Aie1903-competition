"""Boundary and protocol tests using synthetic fixtures, never a scientific score."""
from __future__ import annotations
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aligned_gpu import grouping, sha
from evaluate_aligned import AlignedCache, calibrated_baseline
from retrieval_pilot import forecast


def main():
    plan = json.loads((HERE / "retrieval_plan.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(20260924)
    # Synthetic changing histories exercise neighbour indexing and column recovery.
    values = np.exp(rng.normal(12, .15, (864, 20)))
    b, p, info = forecast(values[:576], plan)
    permutation = rng.permutation(values.shape[1])
    bp, pp, ip = forecast(values[:576, permutation], plan)
    np.testing.assert_allclose(bp[:, np.argsort(permutation)], b)
    np.testing.assert_allclose(pp[:, np.argsort(permutation)], p, rtol=1e-10)
    assert info["latest_donor_label"] < 576
    empty_base, empty_pred, empty_info = forecast(values[:288], plan)
    np.testing.assert_array_equal(empty_base, empty_pred)
    assert empty_info["donor_windows"] == 0
    grouped = grouping(values[:576], max_group=7)
    assert sorted(sum(grouped, [])) == list(range(20))
    assert all(1 <= len(g) <= 7 for g in grouped)
    assert grouped == grouping(values[:576], max_group=7)

    with tempfile.TemporaryDirectory(prefix="forecast_protocol_") as folder:
        root = Path(folder)
        data, cache, result = root / "data", root / "cache", root / "result"
        data.mkdir(); cache.mkdir()
        cols = [f"Cell_{i:03d}" for i in range(1, 218)]
        timestamps = pd.date_range("2024-11-30 23:00", periods=1728 + 289, freq="5min")
        level = np.linspace(500_000, 1_500_000, 217)
        y = np.tile(level, (1728, 1))
        train = pd.DataFrame(y, columns=cols)
        train.insert(0, "timestamp", timestamps[:1728])
        test = pd.DataFrame(np.full((289, 217), np.nan), columns=cols)
        test.insert(0, "timestamp", timestamps[1728:])
        train.to_csv(data / "cell_217_train.csv", index=False)
        test.to_csv(data / "cell_217_test.csv", index=False)
        for origin in [288, 576, 864, 1152]:
            for model, mode, mult in [("chronos", "base", 1.2), ("timesfm", "base", 1.2),
                                      ("chronos", "cross", 1.14), ("timesfm", "symmetric", 1.1), ("timesfm", "grouped", 1.12)]:
                if mode == "symmetric" and origin == 864:
                    mult = 10.0  # Tune winner MUST fail; a runner must not try the next candidate.
                arr = np.tile(level * mult, (289, 1))
                stem = cache / f"{model}_{mode}_{origin}"
                np.savez_compressed(stem.with_suffix(".npz"), q40=arr, q50=arr)
                meta = {"schema": "aligned_289_v1", "horizon": 289, "origin_index": origin,
                        "model": model, "mode": mode, "columns": cols, "origin": str(timestamps[origin]),
                        "data_sha256": sha(data / "cell_217_train.csv"), "prediction_sha256": sha(stem.with_suffix(".npz")),
                        "checkpoint_files": {"fixture": "synthetic"}, "runtime_source_sha256": "synthetic",
                        "packages": {"fixture": "synthetic"}, "script_sha256": "synthetic", "helpers_sha256": {},
                        "settings": {"cross_learning": mode == "cross", "use_symmetric_averaging": mode == "symmetric"}}
                stem.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
        ac = AlignedCache(cache, train, cols, data)
        base, factor, n = calibrated_baseline(ac, y, 864)
        assert n == 576  # No duplicate and no boundary timestamp 864 in calibration.
        poisoned = y.copy(); poisoned[864:] = 1e30
        np.testing.assert_array_equal(base, calibrated_baseline(ac, poisoned, 864)[0])
        command = [sys.executable, "-Xutf8", str(HERE / "evaluate_aligned.py"), "", "--cache", str(cache), "--data-dir", str(data), "--output-dir", str(result)]
        for stage in ["tune", "confirm"]:
            command[3] = stage
            run = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
            assert run.returncode == 0, run.stderr
        frozen = json.loads((result / "frozen.json").read_text())
        confirm = json.loads((result / "confirm.json").read_text())
        assert frozen["chosen"] == "timesfm_symmetric"
        assert len(confirm["rows"]) == 1 and not confirm["rows"][0]["passes_gate"]
        command[3] = "audit"
        refused = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
        assert refused.returncode != 0 and "confirmation failed" in refused.stderr
        assert not (result / "audit.json").exists()
        # Altering a numeric cache without updating its provenance is rejected.
        np.savez_compressed(cache / "chronos_base_576.npz", q40=np.ones((289, 217)), q50=np.ones((289, 217)))
        try:
            ac.read("chronos", "base", 576)
        except ValueError as exc:
            assert "changed prediction file" in str(exc)
        else:
            raise AssertionError("cache change went undetected")
    checks = ["retrieval column permutation equivariance", "entire donor future strictly historical", "no-donor fallback",
              "seeded grouping partitions columns", "calibration purges overlapping boundary and deduplicates timestamps",
              "calibration ignores poisoned future", "one frozen confirmation", "failed confirmation blocks audit",
              "cache corruption rejected"]
    (HERE / "checks.json").write_text(json.dumps({"status": "pass", "checks": checks, "data": "synthetic fixtures; no model accuracy measured"}, indent=2), encoding="utf-8")
    print(json.dumps({"status": "pass", "checks": len(checks)}))


if __name__ == "__main__":
    main()
