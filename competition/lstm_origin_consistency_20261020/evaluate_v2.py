"""DEV-only pure-composition scoring; never imports or reads hybrid predictions."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import runner as r

EPS = 1e-8
KEYS = ["MAE", "RMSE", "MAPE", "M3", "M6"]
REFS = {
    "bestpure": "volatility_subsets_20261019/runs/final/pure/gated_t300000_cell_block_exclude_M3",
    "ungated_bestpure": "lstm_refine_20261018/runs/cache_final/head09_alpha0p25",
    "old_normal": "lstm_accuracy_next/runs/final/member2/equal_average",
    "pure9": "lstm_accuracy_next/runs/final/ensemble/equal_average",
}


def load_ref(name, origin):
    assert origin in r.DEV, "This selection entry is DEV-only"
    return np.load(r.PROJECT / REFS[name] / f"{origin}.npy", allow_pickle=False).astype(np.float64)


def frozen_gate(raw, origin, p):
    assert p.shape == (289, 217)
    rows = np.arange(origin - 288, origin)
    z = np.clip(np.log(raw[rows]) - np.log(raw[rows - 288]), -np.log(3.), np.log(3.))
    blocks = ((rows % 288) * 6) // 288
    v = np.stack([np.minimum(.5 * z[blocks == b].var(0), 1.) for b in range(6)])
    future_blocks = (((origin + np.arange(289)) % 288) * 6) // 288
    return p * (np.exp(np.clip(-.1 * v[future_blocks] * 300000 / (p + 300000),
                              -np.log(1.5), 0.)) * 1.0045)


def summary(ratios):
    x = np.asarray(ratios, dtype=np.float64)
    return dict(ratios=x.tolist(), mean_ratio=float(x.mean()), mean_gain_percent=float((1 - x.mean()) * 100),
                metric_gain_percent=dict(zip(KEYS, ((1 - x.mean(0)) * 100).tolist())),
                improved_metrics=int((x.mean(0) < 1 - EPS).sum()),
                winning_windows=int((x.mean(1) < 1 - EPS).sum()),
                worst_ratio=float(x.max()), worst_regression_percent=float((x.max() - 1) * 100))


def main_gate(s):
    return s["mean_ratio"] < 1 - EPS and s["improved_metrics"] >= 4 and s["winning_windows"] >= 2 and s["worst_ratio"] <= 1.02 + EPS


def control_gate(s):
    return s["mean_ratio"] < 1 - EPS and s["winning_windows"] >= 2 and s["worst_ratio"] <= 1.02 + EPS


def scores(data, predictions):
    return np.array([[r.acc.metrics(data.values[o:o+289], predictions[o])[k] for k in KEYS] for o in r.DEV])


def reference_hashes():
    return {str((Path(path) / f"{o}.npy")).replace("\\", "/"): r.sha(r.PROJECT / path / f"{o}.npy")
            for path in REFS.values() for o in r.DEV}


def evaluate():
    registration = r.guard()
    assert r.read(r.ROOT / "runs/gate_verification_linux.json")["exact_original_cache"]
    assert registration["reference_dev_hashes"] == reference_hashes()
    assert r.read(r.ROOT / "runs/audit_cuda.json")["passed"]
    data = r.acc.Data()
    refs = {name: {o: load_ref(name, o) for o in r.DEV} for name in REFS}
    for o in r.DEV:
        np.testing.assert_array_equal(frozen_gate(data.values[:o], o, refs["ungated_bestpure"][o]), refs["bestpure"][o])
    result = []
    score_by_id = {}
    for recipe in r.configs():
        for step in r.STEPS:
            key = recipe["id"] + f"_step{step}"
            pred = {}
            hashes = {}
            member_hashes = {}
            init_hashes, draws_hashes, dropout_hashes = [], [], []
            for o in r.DEV:
                members = []
                for seed in r.SEEDS:
                    folder = r.folder(recipe["id"], seed, o)
                    complete = r.read(folder / "complete.json")
                    init_hashes.append(complete["initial_sha256"])
                    draws_hashes.append(complete["sampler_sha256"])
                    dropout_hashes.append(complete["dropout_rng_sha256"])
                    path = folder / f"step{step:04}.npy"
                    members.append(np.load(path, allow_pickle=False))
                    member_hashes[str(path.relative_to(r.ROOT)).replace("\\", "/")] = r.sha(path)
                mean = np.mean(members, axis=0)
                raw = refs["ungated_bestpure"][o] + .525 * (mean - refs["old_normal"][o])
                assert np.isfinite(raw).all() and (raw >= 0).all()
                pred[o] = frozen_gate(data.values[:o], o, raw)
                out = r.ROOT / f"runs/development_mean/{key}/{o}.npy"
                out.parent.mkdir(parents=True, exist_ok=True)
                np.save(out, pred[o])
                np.save(out.with_name(f"normal_{o}.npy"), mean)
                hashes[str(o)] = r.sha(out)
            score_by_id[key] = scores(data, pred)
            result.append(dict(id=key, recipe=recipe, step=step, diagnostic_only=not recipe["eligible"],
                               metrics=score_by_id[key].tolist(), prediction_sha256=hashes,
                               member_prediction_sha256=member_hashes, initial_hashes=init_hashes,
                               draws_hashes=draws_hashes, dropout_hashes=dropout_hashes))
    ref_scores = {name: scores(data, refs[name]) for name in ["bestpure", "pure9", "ungated_bestpure"]}
    for row in result:
        step = row["step"]
        ref = dict(ref_scores, paired_zero=score_by_id[f"paired_zero_step{step}"],
                   iid_zero=score_by_id[f"iid_zero_step{step}"],
                   permuted=score_by_id[f"permuted_cosine30_step{step}"])
        row["comparisons"] = {name: summary(score_by_id[row["id"]] / value) for name, value in ref.items()}
        row["eligible"] = bool(not row["diagnostic_only"] and main_gate(row["comparisons"]["bestpure"])
                               and control_gate(row["comparisons"]["paired_zero"]))
        control = next(x for x in result if x["id"] == f"paired_zero_step{step}")
        assert row["initial_hashes"] == control["initial_hashes"]
        assert row["dropout_hashes"] == control["dropout_hashes"]
        if row["recipe"]["id"] != "iid_zero":
            assert row["draws_hashes"] == control["draws_hashes"]
    ranking = sorted([x for x in result if x["eligible"]],
                     key=lambda x: (x["comparisons"]["bestpure"]["improved_metrics"] != 5,
                                    x["comparisons"]["bestpure"]["mean_ratio"],
                                    x["comparisons"]["bestpure"]["worst_ratio"], x["step"], x["id"]))
    r.write(r.ROOT / "runs/all_dev_results.json", result)
    frozen = dict(status="nonempty" if ranking else "empty", development_only=True, CONF_read=False,
                  candidates=ranking[:1], ranking=[x["id"] for x in ranking],
                  all_dev_results_sha256=r.sha(r.ROOT / "runs/all_dev_results.json"),
                  sources=registration["sources"], protocol_sha256=r.sha(r.ROOT / "protocol.json"),
                  reference_dev_hashes=registration["reference_dev_hashes"],
                  evaluator_source_sha256=r.sha(__file__),
                  evaluation_maintenance_sha256=r.sha(r.ROOT / "research/evaluation_roundoff_maintenance.json"))
    r.write(r.ROOT / "runs/frozen.json", frozen)
    for row in sorted(result, key=lambda x: x["comparisons"]["bestpure"]["mean_ratio"]):
        x = row["comparisons"]["bestpure"]
        print(row["id"], round(x["mean_gain_percent"], 6), x["improved_metrics"], x["winning_windows"], row["eligible"])
    print("FROZEN", frozen["status"])


if __name__ == "__main__":
    evaluate()
