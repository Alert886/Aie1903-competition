"""Seal development-only choices before any new confirmation scoring."""
from pathlib import Path
import hashlib
import json
import sys
import zipfile
import evaluation as ev

R = Path(__file__).resolve().parent
P = R.parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = R / "global_frozen.json"
    assert not out.exists(), "An existing freeze is immutable"
    ev.verify_baseline()
    files = {}

    def bind(path, expected=None):
        actual = digest(path)
        if expected is not None:
            assert actual == expected, path
        files[path.relative_to(P).as_posix()] = actual

    for name in ["global_freeze.py", "evaluation.py", "baseline_registration.json",
                 "goal_clarification.json", "audit_interventions.py",
                 "foundation_subspace_20261020_audit.json"]:
        bind(R / name)
    assert read(R / "foundation_subspace_20261020_audit.json")["passed"]
    branches = ["foundation_subspace_20261020", "fusion_pit_bagging_20261020"]
    candidates = []
    for branch in branches:
        root = P / branch
        for name in ["protocol.json", "source_registration.json", "runs/frozen.json",
                     "confirm.py", "confirm_native.py"]:
            bind(root / name)
        registration = read(root / "source_registration.json")
        for name, sha in registration["sources"].items():
            bind(P / name, sha)
        frozen = read(root / "runs/frozen.json")
        for row in frozen["selected"]:
            predictions = {}
            for origin in ev.DEV:
                item = row["predictions"][str(origin)]
                assert digest(P / item["path"]) == item["sha256"]
                predictions[origin] = ev.load(P / item["path"])
            current = ev.evaluate(predictions)
            target = ev.evaluate(predictions, reference=P / "accuracy_seed_next/runs/objective_blend/equal_average")
            assert current["eligible"]
            candidates.append(dict(project=branch, name=row["name"],
                                   coefficients=row["coefficients"],
                                   development_current=current,
                                   development_target=target))
    bag = P / "fusion_pit_bagging_20261020"
    for name in ["runs/independent_audit.json", "runs/confirmation_driver_verification.json",
                 "confirmation_source_registration.json"]:
        bind(bag / name)
    assert read(bag / "runs/independent_audit.json")["passed"]
    assert read(bag / "runs/confirmation_driver_verification.json")["passed"]
    pure = P / "lstm_paired_sampling_20261020"
    for name in ["protocol.json", "runs/registration.json", "runs/frozen.json",
                 "sampling.py", "evaluate.py", "register.py"]:
        bind(pure / name)
    for name, sha in read(pure / "runs/registration.json")["sources"].items():
        bind(P / name, sha)
    for branch in ["fusion_race_20261020", "fusion_pit_20261020",
                   "foundation_groups_20261020", "sampling_bridge_20261020",
                   "lstm_origin_consistency_20261020"]:
        bind(P / branch / "runs/frozen.json")
    candidates.sort(key=lambda row: (
        -(row["development_current"]["metric_wins"] == 5),
        -round(row["development_target"]["mean_gain_percent"], 7),
        row["project"], row["name"]))
    record = dict(
        confirmation_authorized=True,
        purpose="旧固定基准累计五指标平均相对误差下降至少1%；不是从本轮起点另降1%",
        files=files,
        fusion_candidate_order=candidates,
        selection_rule="First candidate in this DEV-only order passing current AND target ALL eligibility; never rank on CONF.",
        goal_rule="Selected candidate passes both eligibility gates and direct 30-ratio target mean gain >= 1%.",
        pure_order=["paired_zero_step100", "iid_zero_step100"],
        confirmation_origins=ev.CONF, final_origin=1728,
        historical_exploration=True, blind_test=False,
        forbid_refit_after_confirmation=True, official_submission=False)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # A small portable bundle ensures the remote release guard sees the exact same bytes.
    bundle = Path(sys.argv[1])
    assert not bundle.exists()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for name in files:
            z.write(P / name, name)
        z.write(out, out.relative_to(P).as_posix())
    print(json.dumps(dict(global_sha256=digest(out), bound_files=len(files),
                         order=[(r["project"], r["name"]) for r in candidates],
                         bundle=str(bundle)), ensure_ascii=False))


if __name__ == "__main__":
    main()
