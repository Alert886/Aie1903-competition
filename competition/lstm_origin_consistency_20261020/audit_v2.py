"""Independent NumPy metric/formula/selection audit, no training/evaluator import."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
DEV = [720, 864, 1008]
SEEDS = [42, 1903, 2026]
EPS = 1e-8
KEYS = ["MAE", "RMSE", "MAPE", "M3", "M6"]


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def metric(y, p):
    e = p - y
    a = np.abs(e)
    return np.array([a.mean(), np.sqrt(np.square(e).mean()), 100 * (a / y).mean(),
                     100 * (a[y >= 3e5] / y[y >= 3e5]).mean(),
                     100 * (a[y >= 1e6] / y[y >= 1e6]).mean()])


def main(allow_cross_platform_roundoff=False):
    reg = read(ROOT / "runs/registration.json")
    frozen = read(ROOT / "runs/frozen.json")
    rows = read(ROOT / "runs/all_dev_results.json")
    assert len(rows) == 14 and sum(not x["diagnostic_only"] for x in rows) == 8
    assert frozen["sources"] == reg["sources"] and not frozen["CONF_read"]
    assert frozen["evaluator_source_sha256"] == sha(ROOT / "evaluate_v2.py")
    assert frozen["evaluation_maintenance_sha256"] == sha(ROOT / "research/evaluation_roundoff_maintenance.json")
    for p, h in reg["sources"].items():
        assert sha(P / p) == h
    for p, h in reg["reference_dev_hashes"].items():
        assert sha(P / p) == h
    assert sha(ROOT / "runs/all_dev_results.json") == frozen["all_dev_results_sha256"]
    y = pd.read_csv(P / "lstm_scratch/data/cell_217_train.csv", nrows=1297).iloc[:, 1:].to_numpy(np.float64)
    base = "lstm_refine_20261018/runs/cache_final/head09_alpha0p25"
    normal = "lstm_accuracy_next/runs/final/member2/equal_average"
    refs = {"bestpure": "volatility_subsets_20261019/runs/final/pure/gated_t300000_cell_block_exclude_M3",
            "pure9": "lstm_accuracy_next/runs/final/ensemble/equal_average", "ungated_bestpure": base}
    score = {}
    count = 0
    exact_composition_count = 0
    max_composition_relative_error = 0.
    for row in rows:
        score[row["id"]] = []
        for origin in DEV:
            members = []
            for seed in SEEDS:
                p = ROOT / f'runs/models/{row["recipe"]["id"]}/{seed}/{origin}/step{row["step"]:04}.npy'
                key = str(p.relative_to(ROOT)).replace("\\", "/")
                assert sha(p) == row["member_prediction_sha256"][key]
                members.append(np.load(p, allow_pickle=False))
            m = np.mean(members, 0)
            raw = np.load(P / base / f"{origin}.npy") + .525 * (m - np.load(P / normal / f"{origin}.npy"))
            ix = np.arange(origin - 288, origin)
            changes = np.clip(np.log(y[ix]) - np.log(y[ix - 288]), -np.log(3), np.log(3))
            block = ((ix % 288) * 6) // 288
            v = np.stack([np.minimum(.5 * changes[block == b].var(0), 1.) for b in range(6)])
            v = v[(((origin + np.arange(289)) % 288) * 6) // 288]
            expected = raw * (np.exp(np.clip(-.1 * v * 300000 / (raw + 300000), -np.log(1.5), 0)) * 1.0045)
            p = ROOT / f'runs/development_mean/{row["id"]}/{origin}.npy'
            assert sha(p) == row["prediction_sha256"][str(origin)]
            actual = np.load(p, allow_pickle=False)
            exact_composition_count += int(np.array_equal(expected, actual))
            max_composition_relative_error = max(max_composition_relative_error, float(np.max(abs(expected-actual)/np.maximum(actual, 1.))))
            if allow_cross_platform_roundoff:
                np.testing.assert_allclose(expected, actual, rtol=1e-14, atol=1e-10)
            else:
                np.testing.assert_array_equal(expected, actual)
            np.testing.assert_array_equal(m, np.load(p.with_name(f"normal_{origin}.npy"), allow_pickle=False))
            score[row["id"]].append(metric(y[origin:origin+289], actual))
            count += 1
        score[row["id"]] = np.array(score[row["id"]])
        np.testing.assert_allclose(score[row["id"]], row["metrics"], rtol=1e-12, atol=1e-10)
    reference = {n: np.array([metric(y[o:o+289], np.load(P / path / f"{o}.npy")) for o in DEV])
                 for n, path in refs.items()}
    comparisons = 0
    selected = []
    for row in rows:
        step = row["step"]
        rs = dict(reference, paired_zero=score[f"paired_zero_step{step}"],
                  iid_zero=score[f"iid_zero_step{step}"], permuted=score[f"permuted_cosine30_step{step}"])
        for n, value in rs.items():
            x = score[row["id"]] / value
            s = row["comparisons"][n]
            np.testing.assert_allclose(x, s["ratios"], rtol=1e-12, atol=1e-14)
            assert abs(x.mean() - s["mean_ratio"]) < 1e-12
            assert abs((1 - x.mean()) * 100 - s["mean_gain_percent"]) < 1e-9
            assert int((x.mean(0) < 1-EPS).sum()) == s["improved_metrics"]
            assert int((x.mean(1) < 1-EPS).sum()) == s["winning_windows"]
            assert abs(x.max() - s["worst_ratio"]) < 1e-12
            np.testing.assert_allclose((1-x.mean(0))*100, [s["metric_gain_percent"][k] for k in KEYS],
                                       rtol=1e-10, atol=1e-9)
            comparisons += 1
        x = score[row["id"]] / reference["bestpure"]
        c = score[row["id"]] / rs["paired_zero"]
        eligible = (not row["diagnostic_only"] and x.mean() < 1-EPS
                    and (x.mean(0) < 1-EPS).sum() >= 4 and (x.mean(1) < 1-EPS).sum() >= 2 and x.max() <= 1.02+EPS
                    and c.mean() < 1-EPS and (c.mean(1) < 1-EPS).sum() >= 2 and c.max() <= 1.02+EPS)
        assert bool(eligible) == row["eligible"]
        if eligible:
            selected.append(row)
    selected.sort(key=lambda r: (r["comparisons"]["bestpure"]["improved_metrics"] != 5,
                                r["comparisons"]["bestpure"]["mean_ratio"],
                                r["comparisons"]["bestpure"]["worst_ratio"], r["step"], r["id"]))
    assert frozen["ranking"] == [x["id"] for x in selected]
    assert [x["id"] for x in frozen["candidates"]] == [x["id"] for x in selected[:1]]
    cuda = read(ROOT / "runs/audit_cuda.json")
    assert cuda["passed"] and cuda["count"] == 126
    for row in cuda["rows"]:
        d = ROOT / f'runs/models/{row["recipe"]}/{row["seed"]}/{row["origin"]}'
        assert sha(d / f'step{row["step"]:04}.pt') == row["checkpoint_sha256"]
        assert sha(d / f'step{row["step"]:04}.npy') == row["prediction_sha256"]
    result = dict(passed=True, rows=len(rows), comparisons=comparisons, mean_composition_replays=count,
                  exact_mean_composition_replays=exact_composition_count,
                  max_composition_relative_error=max_composition_relative_error,
                  cross_platform_roundoff_permitted=allow_cross_platform_roundoff,
                  checkpoint_hashes=126, CONF_read=False, selected=[x["id"] for x in selected[:1]],
                  audit_source_sha256=sha(__file__), frozen_sha256=sha(ROOT / "runs/frozen.json"))
    name = "independent_audit_local.json" if allow_cross_platform_roundoff else "independent_audit.json"
    (ROOT / "runs" / name).write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps(result))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--allow-cross-platform-roundoff", action="store_true")
    main(p.parse_args().allow_cross_platform_roundoff)
