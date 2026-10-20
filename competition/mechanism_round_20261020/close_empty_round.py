"""Close a research round only if every branch's DEV freeze is empty."""
import time
import evaluation as ev


def main():
    fusion = ev.read(ev.R/"fusion_audit.json")
    assert fusion["passed"] and not fusion["hybrid_upgraded"]
    for name, digest in fusion["files"].items():
        assert ev.sha(ev.P/name) == digest, name
    pure = ev.P/"lstm_shape_time_20261020"
    frozen = ev.read(pure/"runs/frozen.json")
    assert frozen["candidates"] == [], "Nonempty pure candidate requires registered confirmation first."
    independent = ev.read(pure/"runs/independent_audit.json")
    assert independent["passed"] and independent["CONF_read"] is False
    assert independent["frozen_sha256"] == ev.sha(pure/"runs/frozen.json")
    cuda = ev.read(pure/"runs/audit_cuda.json")
    assert cuda["passed"] and len(cuda["rows"]) == 36
    registration = ev.read(pure/"runs/registration.json")
    for name, digest in registration["sources"].items():
        assert ev.sha(ev.P/name) == digest, name
    for row in cuda["rows"]:
        root = pure/f"runs/models/{row['recipe']}/{row['seed']}/{row['origin']}"
        for suffix, field in [("pt", "checkpoint_sha256"), ("npy", "prediction_sha256")]:
            assert ev.sha(root/f"step{row['step']:04}.{suffix}") == row[field]
    results = ev.read(pure/"runs/all_dev_results.json")
    assert len(results) == 4 and not any(row["qualifies"] for row in results)
    files = dict(fusion["files"])
    for name in ["protocol.json", "runs/registration.json", "runs/frozen.json",
                 "runs/independent_audit.json", "runs/audit_cuda.json", "runs/all_dev_results.json"]:
        path = pure/name
        files[path.relative_to(ev.P).as_posix()] = ev.sha(path)
    ev.write(ev.R/"global_frozen.json", dict(
        created_unix=time.time(), confirmation_authorized=False, fusion_candidate_order=[], pure_candidates=[],
        reason="All preregistered DEV selection sets are empty; no new CONF training/scoring or formal forecast.",
        files=files, baseline_registration_sha256=ev.sha(ev.R/"baseline_registration.json")))
    pure_summary = dict(
        training_runs=18, checkpoints=36, improved=False, frozen_candidates=[],
        rows=[dict(id=row["id"], diagnostic_only=row["diagnostic_only"],
                   qualifies=row["qualifies"], comparisons=row["comparisons"]) for row in results],
        audit_sha256=ev.sha(pure/"runs/independent_audit.json"))
    ev.write(ev.R/"final_audit.json", dict(
        passed=True, hybrid_upgraded=False, pure_upgraded=False, retained_candidate=fusion["retained_candidate"],
        retained_cumulative_gain_percent=fusion["retained_cumulative_gain_percent"],
        new_retained_hybrid_gain_percent=0., branches=fusion["branches"], pure=pure_summary,
        official_csv=fusion["official_csv"], fits=102, new_native_DEV_predictions=12,
        no_new_confirmation=True, no_competition_submission=True,
        global_frozen_sha256=ev.sha(ev.R/"global_frozen.json"),
        fusion_audit_sha256=ev.sha(ev.R/"fusion_audit.json"), sources=files,
        closing_source_sha256=ev.sha(__file__), historical_exploration=True, blind_test=False))
    print("ROUND_CLOSED_NO_UPGRADE", fusion["retained_candidate"])


if __name__ == "__main__":
    main()
