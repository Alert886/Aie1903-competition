"""Independent DEV audit of the parent's finite two-coefficient interventions."""
from pathlib import Path
import argparse
import importlib.util
import json
import sys
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(ROOT))
import evaluation as ev


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", choices=["foundation_groups_20261020", "foundation_subspace_20261020", "sampling_bridge_20261020"])
    args = parser.parse_args()
    r = P/args.project
    spec = importlib.util.spec_from_file_location("_intervention_common", r/"common.py")
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    protocol = c.guard()
    data = read(r/"runs/development.json")
    frozen = read(r/"runs/frozen.json")
    assert frozen["development_sha256"] == sha(r/"runs/development.json")
    assert data["total_fits"] == protocol["fits"]
    rows = data["rows"]+data["controls"]
    assert len(rows) == protocol["fits"]
    maximum_difference = 0.
    maximum_metric_difference = 0.
    for row in rows:
        predictions = {}
        coefficients = np.array(row["coefficients"])
        for o in ev.DEV:
            g, direction = c.design(o, row["method"], row["control"])
            rebuilt = g + direction @ coefficients
            record = row["predictions"][str(o)]
            assert sha(P/record["path"]) == record["sha256"]
            actual = ev.load(P/record["path"])
            np.testing.assert_array_equal(rebuilt, actual)
            maximum_difference = max(maximum_difference, float(abs(rebuilt-actual).max()))
            predictions[o] = actual
        result = ev.evaluate(predictions)
        delta = float(abs(np.array(result["ratios"])-np.array(row["current"]["ratios"])).max())
        assert delta < 1e-13
        maximum_metric_difference = max(maximum_metric_difference, delta)
        assert result["eligible"] == row["current"]["eligible"]
        expected = row["method"] in c.ELIGIBLE and not row["control"] and row["feasible"] and result["eligible"]
        assert row["eligible_for_freeze"] == expected
    for row in frozen["selected"]:
        assert row in data["rows"] and row["eligible_for_freeze"]
    partition_checks = []
    if args.project.startswith("foundation_"):
        for o in ev.DEV:
            expected = c.groups(ev.Data().values[:o], o)
            actual = read(r/f"runs/groups/{o}.json")["labels"]
            for key, labels in expected.items():
                np.testing.assert_array_equal(labels, actual[key])
            partition_checks.append(dict(origin=o, cross_platform_partition_exact=True))
    report = dict(passed=True, project=args.project, fits=len(rows), formulas=len(rows)*3,
                  maximum_prediction_difference=maximum_difference,
                  maximum_metric_ratio_difference=maximum_metric_difference,
                  partition_checks=partition_checks, selected=[x["name"] for x in frozen["selected"]],
                  frozen_sha256=sha(r/"runs/frozen.json"), source_sha256=sha(__file__),
                  CONF_read=False)
    out = ROOT/(args.project+"_audit.json")
    assert not out.exists()
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
