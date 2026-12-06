"""Recompute frozen candidates independently and apply the DEV-only order."""
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
import pandas as pd
import evaluation as ev

P = ev.P
R = ev.R


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    frozen = read(R / "global_frozen.json")
    for path, h in frozen["files"].items():
        assert sha(P / path) == h, path
    rows = []
    for recipe in frozen["fusion_candidate_order"]:
        project, name = recipe["project"], recipe["name"]
        root = P / project
        report = read(root / "runs/confirmation.json")
        entry = next(x for x in report.get("rows", report.get("candidates", [])) if x["name"] == name)
        predictions = {}
        inputs = {}
        max_error = 0.
        for o in ev.ALL + [1728]:
            basepath = ev.BASE / f"{o}.npy"
            g = ev.load(basepath)
            inputs[basepath.relative_to(P).as_posix()] = sha(basepath)
            if project == "foundation_subspace_20261020":
                family = name.split("_mean_")[0]
                def native(method):
                    path = root / f"runs/native/{method}/{o}.npy"
                    meta = read(path.with_suffix(".json"))
                    assert sha(path) == meta["sha256"]
                    inputs[path.relative_to(P).as_posix()] = sha(path)
                    a = np.load(path, allow_pickle=False)
                    assert a.shape == (9, 217, 289)
                    return np.maximum(a[4].T.astype(float), 0)
                q = np.stack([native(f"{family}_s{s}") for s in [42, 1903, 2026]]).mean(0)
                delta = q - native("joint")
            else:
                if o in ev.DEV:
                    paths = [root / f"runs/experts/point_bag/{o}.npy",
                             P / f"fusion_pit_20261020/runs/experts/prior_mape/{o}.npy"]
                else:
                    paths = [root / f"runs/future_points/point_bag/{o}.npy",
                             root / f"runs/future_points/prior/{o}.npy"]
                for path in paths:
                    inputs[path.relative_to(P).as_posix()] = sha(path)
                delta = ev.load(paths[0]) - ev.load(paths[1])
            d = np.clip(g / (g + 1e6) * delta, -.5 * g, .5 * g)
            p = g + np.stack([d, g], -1) @ np.array(recipe["coefficients"])
            rec = entry.get("files", entry.get("predictions"))[str(o)]
            assert sha(P / rec["path"]) == rec["sha256"]
            expected = ev.load(P / rec["path"])
            np.testing.assert_array_equal(p, expected)
            predictions[o] = p
            max_error = max(max_error, float(abs(p - expected).max()))
        reports = {ref: {stage: ev.evaluate(predictions, origins, base) for stage, origins in [
            ("development", ev.DEV), ("confirmation", ev.CONF), ("all", ev.ALL)]}
            for ref, base in [("current", ev.BASE),
                              ("target", P / "accuracy_seed_next/runs/objective_blend/equal_average")]}
        for ref in reports:
            for stage in reports[ref]:
                np.testing.assert_allclose(reports[ref][stage]["ratios"],
                                           entry[ref][stage]["ratios"], atol=1e-14, rtol=0)
        csv = P / entry["official_csv"]["path"]
        assert sha(csv) == entry["official_csv"]["sha256"]
        frame = pd.read_csv(csv, float_precision="round_trip")
        data = ev.Data()
        assert frame.columns.tolist() == ["timestamp", *data.columns]
        assert frame.shape == (289, 218) and not frame.isna().any().any()
        assert frame["timestamp"].tolist() == data.timestamps[1728:].strftime("%Y-%m-%d %H:%M:%S").tolist()
        np.testing.assert_allclose(frame.iloc[:, 1:].to_numpy(), predictions[1728], atol=1e-8, rtol=0)
        ok = all(reports[ref]["all"]["eligible"] for ref in reports)
        rows.append(dict(project=project, name=name, coefficients=recipe["coefficients"],
                         **reports, qualifies_upgrade=ok,
                         cumulative_goal_met=bool(ok and reports["target"]["all"]["mean_gain_percent"] >= 1),
                         maximum_replay_difference=max_error, required_inputs=inputs,
                         predictions=entry.get("files", entry.get("predictions")),
                         official_csv=entry["official_csv"]))
    selected = next((x for x in rows if x["qualifies_upgrade"]), None)
    result = dict(passed=True, rows=rows, selected=selected,
                  cumulative_goal_met=bool(selected and selected["cumulative_goal_met"]),
                  global_frozen_sha256=sha(R / "global_frozen.json"),
                  audit_source_sha256=sha(Path(__file__)),
                  selection_uses_confirmation_ranking=False,
                  historical_exploration=True, blind_test=False, official_submission=False)
    out = R / "final_audit.json"
    assert not out.exists()
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(selected=None if selected is None else selected["name"],
                         goal_met=result["cumulative_goal_met"],
                         results=[dict(name=x["name"], current=x["current"]["all"]["mean_gain_percent"],
                                       target=x["target"]["all"]["mean_gain_percent"],
                                       eligible=x["qualifies_upgrade"]) for x in rows]), ensure_ascii=False))


if __name__ == "__main__":
    main()
