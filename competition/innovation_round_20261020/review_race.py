"""Parent-side DEV audit. Never loads CONF predictions or labels."""
from pathlib import Path
import json
import sys
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(ROOT))
import evaluation as ev

R = P / "fusion_race_20261020"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ev.verify_baseline()
    protocol = read(R / "protocol.json")
    registration = read(R / "source_registration.json")
    assert registration["protocol_sha256"] == sha(R / "protocol.json")
    for path, digest in registration["sources"].items():
        assert sha(P / path) == digest, path
    binding = read(R / "runs/expert_binding.json")
    for path, digest in binding["files"].items():
        assert sha(P / path) == digest, path
    frozen = read(R / "runs/frozen.json")
    assert frozen["development_sha256"] == sha(R / "runs/development.json")
    result = read(R / "runs/development.json")
    assert result["total_fits"] == 48
    assert len(result["rows"]) == 42 and len(result["controls"]) == 6
    rows = result["rows"] + result["controls"]
    assert len({row["name"] for row in rows}) == 48
    verified = []
    for row in rows:
        predictions = {}
        for o in ev.DEV:
            record = row["predictions"][str(o)]
            path = P / record["path"]
            assert sha(path) == record["sha256"]
            actual = ev.load(path)
            base = ev.load(ev.BASE / f"{o}.npy")
            coefficients = np.array(row["coefficients"])
            if row["control"]:
                rebuilt = base + base[..., None] @ coefficients
            else:
                expert = ev.load(R / "runs/experts" / row["method"] / f"{o}.npy")
                direction = np.stack([np.clip(expert - base, -.5 * base, .5 * base), base], -1)
                rebuilt = base + direction @ coefficients
            np.testing.assert_array_equal(actual, rebuilt)
            predictions[o] = actual
        check = ev.evaluate(predictions)
        np.testing.assert_allclose(check["ratios"], row["current"]["ratios"], rtol=0, atol=1e-13)
        assert check["eligible"] == row["actual_user_eligible"]
        verified.append(dict(name=row["name"], gain=check["mean_gain_percent"],
                             metric_wins=check["metric_wins"], fold_wins=check["fold_wins"],
                             eligible=check["eligible"], feasible=row["feasible"]))
    for selected in frozen["selected"]:
        assert selected["method"] == protocol["eligible_method"]
        assert selected["eligible_for_freeze"] and selected["feasible"]
        original = next(x for x in rows if x["name"] == selected["name"])
        assert original == selected
    # Inspect complete provenance, not only the example cells chosen by load.
    inspected = 0
    for o in ev.DEV:
        neighbors = read(R / "runs/neighbors" / f"{o}.json")
        assert len(neighbors["main"]) == 217
        for cell in neighbors["main"]:
            records = cell["neighbors"]
            assert len(records) == 60
            assert sum(int(x["keep"]) for x in records) == cell["kept"] >= 30
            for rec in records:
                m = rec["origin"]
                assert m + 289 <= o
                ix = np.asarray(rec["aligned_residual_indices"])
                np.testing.assert_array_equal(ix, (o - m + np.arange(289)) % 288)
                assert ix[0] == ix[288] and np.all(m + ix < o)
                assert 0 <= rec["cell"] < 217 and rec["distance"] >= 0
                assert rec["query_scale"] > 0 and rec["history_scale"] > 0
                inspected += 1
    best = lambda subset: sorted(subset, key=lambda x: -x["gain"])[:1]
    report = dict(passed=True, stage="DEV only", fits_checked=len(rows),
                  neighbor_records_checked=inspected, exact_prediction_rebuild=True,
                  independent_metric_recompute=True, maturity_and_289_alignment=True,
                  selected=[x["name"] for x in frozen["selected"]],
                  main_best=best([x for x in verified if x["name"].startswith("joint_clock_consensus_")]),
                  control_best=best([x for x in verified if not x["name"].startswith("joint_clock_consensus_")]),
                  results_sha256=sha(R / "runs/development.json"),
                  frozen_sha256=sha(R / "runs/frozen.json"),
                  reviewer_sha256=sha(__file__), CONF_read=False)
    out = ROOT / "race_development_audit.json"
    assert not out.exists()
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
