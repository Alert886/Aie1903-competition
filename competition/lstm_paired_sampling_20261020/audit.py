"""Independent NumPy confirmation audit. Never runs before fixed results exist."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DEV = [720, 864, 1008]
CONF = [576, 1152, 1439]
ALL = sorted(DEV+CONF+[1728])
SEEDS = [42, 1903, 2026]
NAMES = ["paired_zero", "iid_zero"]
KEYS = ["MAE", "RMSE", "MAPE", "M3", "M6"]


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def metrics(y, p):
    e = np.abs(p-y)
    return np.array([e.mean(), np.sqrt(np.square(e).mean()), 100*(e/y).mean(),
                     100*(e[y>=3e5]/y[y>=3e5]).mean(), 100*(e[y>=1e6]/y[y>=1e6]).mean()])


def gate(x, o, p):
    indices = np.arange(o-288, o)
    changes = np.clip(np.log(x[indices])-np.log(x[indices-288]), -np.log(3.), np.log(3.))
    block = (indices%288)*6//288
    variance = np.stack([np.minimum(.5*np.var(changes[block==b], axis=0), 1.) for b in range(6)])
    variance = variance[((o+np.arange(289))%288)*6//288]
    return p*(np.exp(np.clip(-.1*variance*300000/(p+300000), -np.log(1.5), 0.))*1.0045)


def main(allow_roundoff):
    result = read(ROOT/"runs/confirmation_results.json")
    reg = read(ROOT/"runs/registration.json")
    frozen = read(ROOT/"runs/frozen.json")
    authorization = read(ROOT/"runs/confirmation_authorization.json")
    assert authorization["global_frozen"] and authorization["previous_gpu_owner_released"]
    assert sha(PROJECT/authorization["global_frozen_path"]) == authorization["global_frozen_sha256"]
    assert sha(ROOT/"runs/frozen.json") == result["frozen_sha256"]
    assert frozen["candidate_order"] == ["paired_zero_step100", "iid_zero_step100"]
    for rel, h in {**reg["sources"], **reg["reused_DEV_files"], **result["reference_sha256"]}.items():
        assert sha(PROJECT/rel) == h, rel
    train = PROJECT/"lstm_scratch/data/cell_217_train.csv"
    test = PROJECT/"lstm_scratch/data/cell_217_test.csv"
    assert sha(train) == reg["data"]["train_sha256"] and sha(test) == reg["data"]["test_sha256"]
    truth = pd.read_csv(train).iloc[:,1:].to_numpy(np.float64)
    test_table = pd.read_csv(test)
    expected_columns = test_table.columns.tolist()
    cuda = read(ROOT/"runs/audit_cuda.json")
    assert cuda["passed"] and cuda["count"] == 24
    for row in cuda["rows"]:
        folder = ROOT/f"runs/models/{row['recipe']}/{row['seed']}/{row['origin']}"
        assert sha(folder/"step0100.pt") == row["checkpoint_sha256"]
        assert sha(folder/"step0100.npy") == row["prediction_sha256"]
        assert row["reload_max_abs"] == row["future_max_abs"] == 0
    counts = dict(seed_copies=0, normal_means=0, compositions=0, CSV=0, comparisons=0)
    max_relative = 0.
    for name in NAMES:
        predictions = {}
        for o in ALL:
            members = []
            base = np.load(PROJECT/f"lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{o}.npy", allow_pickle=False)
            old_normal = np.load(PROJECT/f"lstm_accuracy_next/runs/final/member2/equal_average/{o}.npy", allow_pickle=False)
            for seed in SEEDS:
                oldroot = PROJECT/"lstm_origin_consistency_20261020" if o in DEV else ROOT
                original = np.load(oldroot/f"runs/models/{name}/{seed}/{o}/step0100.npy", allow_pickle=False)
                copy = np.load(ROOT/f"runs/final/{name}/normal/{seed}/{o}.npy", allow_pickle=False)
                np.testing.assert_array_equal(copy, original)
                members.append(original)
                counts["seed_copies"] += 1
                expected = gate(truth, o, base+.525*(original-old_normal))
                seed_pred = np.load(ROOT/f"runs/final/{name}/{seed}/{o}.npy", allow_pickle=False)
                if allow_roundoff:
                    np.testing.assert_allclose(seed_pred, expected, rtol=1e-14, atol=1e-10)
                else:
                    np.testing.assert_array_equal(seed_pred, expected)
                max_relative = max(max_relative, float(np.max(abs(seed_pred-expected)/np.maximum(abs(expected), 1.))))
                counts["compositions"] += 1
            mean = np.mean(members, axis=0)
            np.testing.assert_array_equal(mean, np.load(ROOT/f"runs/final/{name}/normal/equal_average/{o}.npy"))
            counts["normal_means"] += 1
            expected = gate(truth, o, base+.525*(mean-old_normal))
            predictions[o] = np.load(ROOT/f"runs/final/{name}/equal_average/{o}.npy", allow_pickle=False)
            if allow_roundoff:
                np.testing.assert_allclose(predictions[o], expected, rtol=1e-14, atol=1e-10)
            else:
                np.testing.assert_array_equal(predictions[o], expected)
            max_relative = max(max_relative, float(np.max(abs(predictions[o]-expected)/np.maximum(abs(expected), 1.))))
            counts["compositions"] += 1
            if o in DEV:
                prior = PROJECT/f"lstm_origin_consistency_20261020/runs/development_mean/{name}_step100/{o}.npy"
                np.testing.assert_array_equal(predictions[o], np.load(prior, allow_pickle=False))
        csv = pd.read_csv(ROOT/f"runs/final/{name}/equal_average/candidate.csv")
        assert csv.shape == (289,218) and csv.columns.tolist() == expected_columns
        assert np.array_equal(pd.to_datetime(csv.timestamp), pd.to_datetime(test_table.timestamp))
        np.testing.assert_allclose(csv.iloc[:,1:].to_numpy(), predictions[1728], rtol=1e-14, atol=1e-10)
        assert np.isfinite(csv.iloc[:,1:].to_numpy()).all() and (csv.iloc[:,1:].to_numpy()>=0).all()
        counts["CSV"] += 1
        refs = {"bestpure":"volatility_subsets_20261019/runs/final/pure/gated_t300000_cell_block_exclude_M3",
                "pure9":"lstm_accuracy_next/runs/final/ensemble/equal_average",
                "ungated_bestpure":"lstm_refine_20261018/runs/cache_final/head09_alpha0p25"}
        for ref, path in refs.items():
            for split, origins in {"DEV":DEV, "CONF":CONF, "sixfold":sorted(DEV+CONF)}.items():
                ratio = []
                for o in origins:
                    score = metrics(truth[o:o+289], predictions[o])
                    np.testing.assert_allclose(score, [result["candidates"][name]["metrics"][str(o)][k] for k in KEYS], rtol=1e-13)
                    baseline = metrics(truth[o:o+289], np.load(PROJECT/path/f"{o}.npy", allow_pickle=False))
                    ratio.append(score/baseline)
                ratio = np.array(ratio)
                claimed = result["candidates"][name]["comparisons"][ref][split]
                np.testing.assert_allclose(ratio, claimed["ratios"], rtol=1e-13, atol=1e-14)
                eligible = ratio.mean()<1-1e-8 and (ratio.mean(0)<1-1e-8).sum()>=4 and (ratio.mean(1)<1-1e-8).sum()>len(origins)/2 and ratio.max()<=1.02+1e-8
                assert bool(eligible) == claimed["qualifies"]
                counts["comparisons"] += 1
    audit = dict(passed=True, counts=counts, checkpoint_hashes=24,
                 original_DEV_checkpoints_bound=18, max_relative_formula_difference=max_relative,
                 cross_platform_roundoff_permitted=allow_roundoff,
                 no_reselection=True, frozen_sha256=sha(ROOT/"runs/frozen.json"),
                 confirmation_results_sha256=sha(ROOT/"runs/confirmation_results.json"))
    path = ROOT/("runs/independent_audit_local.json" if allow_roundoff else "runs/independent_audit_linux.json")
    path.write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-cross-platform-roundoff", action="store_true")
    args = parser.parse_args()
    main(args.allow_cross_platform_roundoff)
