"""Recompute Cursor's scores from original arrays and validate frozen file hashes."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research_round2_20260924"))
from common import METRICS, load_cell217, score_flat, relative_mean, accept_candidate
from evaluate_aligned import AlignedCache, calibrated_baseline, candidate_prediction
from aligned_gpu import sha


def main():
    original = json.loads((ROOT / "research_round2_20260924/aligned_evaluation_run1/tune.json").read_text())
    path = HERE / "cursor_cache"
    checked = []
    metadata = {}
    for old_path, expected in original["hashes"].items():
        if "aligned_cache_run1" not in old_path:
            continue
        local = path / Path(old_path).name
        assert sha(local) == expected, local
        checked.append(local.name)
        if local.suffix == ".json":
            m = json.loads(local.read_text())
            metadata[local.stem] = {k: m[k] for k in ["elapsed_seconds", "python", "device", "packages", "runtime_source_sha256", "checkpoint_revision", "origin_index", "settings"]}
    train, _, cols, values = load_cell217(ROOT / "data")
    cache = AlignedCache(path, train, cols, ROOT / "data")
    base, factor, n = calibrated_baseline(cache, values, 576)
    assert n == 288
    ref = score_flat(values[576:865], base)
    np.testing.assert_allclose([ref[m] for m in METRICS], [original["reference"][m] for m in METRICS], rtol=1e-10)
    rows = []
    for row in original["rows"]:
        pred = candidate_prediction(row["name"], cache, values, 576, base, factor)
        score = score_flat(values[576:865], pred)
        np.testing.assert_allclose([score[m] for m in METRICS], [row["score"][m] for m in METRICS], rtol=1e-10)
        rows.append({"name": row["name"], "recomputed": score, "relative_mean": relative_mean(score, ref), "passes_gate": bool(accept_candidate(score, ref))})
    report = {"status": "pass", "checked_files": checked, "reference": ref, "rows": rows, "metadata": metadata,
              "calibration_unique_timestamps": n, "note": "Raw array scores reproduced locally. Reported per-origin times are metadata, not an independent end-to-end benchmark."}
    (HERE / "raw_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": "pass", "checked_files": len(checked), "recomputed_candidates": len(rows), "all_fail": all(not x["passes_gate"] for x in rows)}))


if __name__ == "__main__":
    main()
