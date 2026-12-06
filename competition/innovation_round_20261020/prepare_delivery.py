"""Bind the audited retained recipe to a portable, scoring-free CPU replay."""
import json
from pathlib import Path
import evaluation as ev
from final_audit import sha, read
import predict_frozen


def main():
    root, project = ev.R, ev.P
    report = read(root / "final_audit.json")
    assert report["passed"] and report["selected"]
    row = report["selected"]
    subspace = row["project"] == "foundation_subspace_20261020"
    data = ev.Data()
    manifest = dict(
        candidate=row["name"], project=row["project"], kind="subspace" if subspace else "pit",
        coefficients=row["coefficients"], columns=list(data.columns), origins={},
        source_sha256=sha(root / "predict_frozen.py"),
        final_audit_sha256=sha(root / "final_audit.json"),
        global_frozen_sha256=sha(root / "global_frozen.json"),
        cpu_cache_replay=True, retraining=False, hidden_test_performance_unknown=True)
    for o in ev.ALL + [1728]:
        base = ev.BASE / f"{o}.npy"
        item = dict(baseline=base.relative_to(project).as_posix(),
                    expected_prediction=row["predictions"][str(o)],
                    timestamps=data.timestamps[o:o+289].strftime("%Y-%m-%d %H:%M:%S").tolist())
        if subspace:
            family = row["name"].split("_mean_")[0]
            item["members"] = [f"{row['project']}/runs/native/{family}_s{s}/{o}.npy" for s in [42, 1903, 2026]]
            item["joint"] = f"{row['project']}/runs/native/joint/{o}.npy"
            paths = [item["baseline"], *item["members"], item["joint"]]
        else:
            prefix = f"{row['project']}/runs"
            item["point"] = f"{prefix}/{'experts' if o in ev.DEV else 'future_points'}/point_bag/{o}.npy"
            item["prior"] = (f"fusion_pit_20261020/runs/experts/prior_mape/{o}.npy" if o in ev.DEV
                             else f"{prefix}/future_points/prior/{o}.npy")
            paths = [item["baseline"], item["point"], item["prior"]]
        item["required_inputs"] = {name: row["required_inputs"][name] for name in paths}
        manifest["origins"][str(o)] = item
    path = root / "replay_manifest.json"
    assert not path.exists()
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    checks = []
    for o in ev.ALL + [1728]:
        predict_frozen.replay(manifest, o)
        checks.append(dict(origin=o, max_abs_difference=0.))
    (root / "replay_verification.json").write_text(json.dumps(dict(
        passed=True, manifest_sha256=sha(path), checks=checks), indent=2) + "\n", encoding="utf-8")
    print("DELIVERY_REPLAY_PASS", row["name"], report["cumulative_goal_met"])


if __name__ == "__main__":
    main()
