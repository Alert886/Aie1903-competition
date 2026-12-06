"""Stop a failed pooled fit before accessing any diagnostic-window labels."""

from pathlib import Path

import numpy as np

import study


HERE = Path(__file__).resolve().parent
core = study.core


def main():
    lock = core.read(HERE/"selection.json")
    assert lock["identity"] == study.identity()
    cases = study.parent.previous.load_cases(core.FIT)
    beta = np.asarray(lock["weights"])
    assert (beta >= 0).all() and beta.sum() <= .5+1e-8
    windows, predictions = {}, {}
    for origin, case in cases.items():
        d = study.parent.previous.columns(case["p"], study.parent.teacher(origin))
        p = case["p"]+(d@beta).reshape(case["p"].shape)
        predictions[str(origin)] = p
        windows[str(origin)] = core.compare(case["y"], case["p"], p)
    pooled = core.compare(np.concatenate([c["y"] for c in cases.values()]),
                          np.concatenate([c["p"] for c in cases.values()]),
                          np.concatenate(list(predictions.values())))
    if lock["fit_success"] and min(pooled["gain_pct"]) >= .1-1e-8:
        raise RuntimeError("Fit gate passed; use the frozen diagnostic evaluator")
    np.savez_compressed(HERE/"fit_predictions.npz", **predictions)
    report = {"selection_sha256": core.sha(HERE/"selection.json"),
              "fit_prediction_sha256": core.sha(HERE/"fit_predictions.npz"),
              "finalizer_sha256": core.sha(Path(__file__)), "weekday_proxy": {"fit_pooled": pooled, "fit_windows": windows},
              "gates": {"fit_pooled": False}, "stopped_before_diagnostic": True,
              "1439_scored": False, "legacy_scored": False, "sunday_development_or_reserve_scored": False,
              "offline_gate_passed": False, "accepted_improvement_count": 0, "pending_three_reviews": True,
              "formal_csv": None, "official_submission": False, "official_five_percent_verified": False,
              "new_teacher_training": False}
    core.write(HERE/"evaluation.json", report)
    print(core.json.dumps({"fit_gain_pct": pooled["gain_pct"], "stopped_before1439": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
