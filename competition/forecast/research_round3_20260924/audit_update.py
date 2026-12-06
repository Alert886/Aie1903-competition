"""Independently check the available summary; raw-cache audit is a separate step."""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from common import METRICS, accept_candidate, relative_mean, calendar_block


def main():
    path = ROOT / "research_round2_20260924/aligned_evaluation_run1/tune.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    frozen = json.loads(path.with_name("frozen.json").read_text(encoding="utf-8"))
    rows = []
    for row in data["rows"]:
        score, ref = row["score"], data["reference"]
        ratios = {m: score[m] / ref[m] for m in METRICS}
        r = relative_mean(score, ref)
        wins = sum(score[m] < ref[m] for m in METRICS)
        passed = bool(accept_candidate(score, ref))
        assert abs(r - row["relative_mean"]) < 1e-12 and wins == row["wins"] and passed == row["passes_gate"]
        rows.append({"name": row["name"], "ratios": ratios, "relative_mean": r, "wins": wins, "passes_gate": passed})
    assert all(not row["passes_gate"] for row in rows)
    assert data["chosen"] is None and frozen["chosen"] is None
    assert frozen["confirmation_candidate_count"] == 0 and not data["adopted"]
    assert not path.with_name("confirm.json").exists() and not path.with_name("audit.json").exists()
    assert calendar_block("test", True)["adopted"] is False
    candidate_hash = hashlib.sha256((ROOT / "results/cell_217_candidate.csv").read_bytes()).hexdigest()
    assert candidate_hash == "98ae32a61b4e54064b23f91c0c268063a6f083533a07983b1348ff5e29f2abbc"
    raw_names = sorted({Path(p).name for p in data["hashes"] if "aligned_cache_run1" in p})
    local_cache = HERE / "cursor_cache"
    missing = [p for p in raw_names if not (local_cache / p).exists()]
    out = {"summary_arithmetic": "pass", "rows": rows, "candidate_sha256": candidate_hash,
           "raw_files_missing_locally": missing, "raw_prediction_scores_recomputed": False,
           "limitation": "This script only checks summary arithmetic; see raw_audit.json for independent raw-array score reproduction."}
    (HERE / "summary_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"summary_arithmetic": "pass", "raw_missing": len(missing), "all_candidates_fail": True, "candidate_unchanged": True}))


if __name__ == "__main__":
    main()
