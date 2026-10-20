"""Recompute all 102 DEV fits and verify that none changes the release."""
import numpy as np
import pandas as pd
import evaluation as ev

BRANCHES = {
    "subspace_reliability_20261020": (48, "audit.json"),
    "fusion_huber_decision_20261020": (24, "runs/independent_audit.json"),
    "complementary_groups_20261020": (18, "audit.json"),
    "mechanism_joint_20261020": (12, "audit.json"),
}


def metrics(y, p):
    error = np.abs(y-p)
    result = [error.mean(), np.sqrt(np.mean((y-p)**2)), np.mean(error/y)*100]
    for threshold in [300000, 1000000]:
        mask = y >= threshold
        result.append(np.mean(error[mask]/y[mask])*100)
    return np.asarray(result)


def main():
    ev.verify_baseline()
    # Only DEV labels. No new CONF predictions or scores are read.
    y = pd.read_csv(ev.P/"lstm_scratch/data/cell_217_train.csv", nrows=1297).iloc[:, 1:].to_numpy(float)
    baseline = {o: metrics(y[o:o+289], ev.load(ev.BASE/f"{o}.npy")) for o in ev.DEV}
    branches = []
    bindings = {}
    for folder, (count, audit_name) in BRANCHES.items():
        root = ev.P/folder
        registration = ev.read(root/"source_registration.json")
        assert registration["protocol_sha256"] == ev.sha(root/"protocol.json")
        for name, digest in registration["sources"].items():
            assert ev.sha(ev.P/name) == digest, name
        audit = ev.read(root/audit_name)
        assert audit["passed"]
        frozen = ev.read(root/"runs/frozen.json")
        assert frozen["selected"] == []
        assert frozen.get("CONF_read") is False or frozen.get("CONF_not_read") is True
        development = ev.read(root/"runs/development.json")
        rows = development["rows"]+development["controls"]
        assert len(rows) == count
        maximum = 0.
        for row in rows:
            ratios = []
            for o in ev.DEV:
                item = row["predictions"][str(o)]
                path = ev.P/item["path"]
                assert ev.sha(path) == item["sha256"], path
                p = ev.load(path)
                ratios.append(metrics(y[o:o+289], p)/baseline[o])
            ratios = np.asarray(ratios)
            maximum = max(maximum, float(np.max(abs(ratios-np.asarray(row["current"]["ratios"])))))
            np.testing.assert_allclose(ratios, row["current"]["ratios"], rtol=0, atol=1e-12)
            assert ev.summarize_ratios(ratios)["eligible"] == row["current"]["eligible"]
        best = max(development["rows"], key=lambda x: x["current"]["mean_gain_percent"])
        branches.append(dict(project=folder, fit_count=count, prediction_count=count*3,
                             best_development_name=best["name"], best_development=best["current"],
                             selected=[], maximum_independent_ratio_difference=maximum))
        for name in ["protocol.json", "source_registration.json", "runs/development.json",
                     "runs/frozen.json", audit_name]:
            path = root/name
            bindings[path.relative_to(ev.P).as_posix()] = ev.sha(path)
    prior = ev.read(ev.P/"innovation_round_20261020/final_audit.json")
    selected = prior["selected"]
    csv_item = selected["official_csv"]
    assert ev.sha(ev.P/csv_item["path"]) == csv_item["sha256"]
    table = pd.read_csv(ev.P/csv_item["path"])
    assert table.shape == (289, 218)
    p = table.iloc[:, 1:].to_numpy(float)
    assert np.isfinite(p).all() and (p >= 0).all() and not table.isna().any().any()
    assert table.columns[1:].tolist() == ev.Data().columns
    np.testing.assert_allclose(p, ev.load(ev.BASE/"1728.npy"), rtol=2e-15, atol=1e-8)
    ev.write(ev.R/"fusion_audit.json", dict(
        passed=True, branches=branches, fits=102, predictions=306,
        hybrid_upgraded=False, new_confirmation_scoring=False,
        retained_candidate=selected["name"], official_csv=csv_item,
        retained_cumulative_gain_percent=selected["target"]["all"]["mean_gain_percent"],
        retained_result_is_previous_round=True, baseline_registration_sha256=ev.sha(ev.R/"baseline_registration.json"),
        files=bindings, audit_source_sha256=ev.sha(__file__)))
    print("FUSION_AUDIT_PASS", 102, 306, "retained", selected["name"])


if __name__ == "__main__":
    main()
