"""Fixed candidate confirmation and official-format export; no reselection."""
import numpy as np
import pandas as pd
import sampling as s

KEYS = ["MAE", "RMSE", "MAPE", "M3", "M6"]
EPS = 1e-8


def describe(x):
    x = np.asarray(x, np.float64)
    return dict(ratios=x.tolist(), mean_gain_percent=float(100*(1-x.mean())),
                mean_ratio=float(x.mean()),
                metric_gain_percent=dict(zip(KEYS, (100*(1-x.mean(0))).tolist())),
                improved_metrics=int((x.mean(0)<1-EPS).sum()),
                winning_windows=int((x.mean(1)<1-EPS).sum()),
                worst_regression_percent=float(100*(x.max()-1)),
                qualifies=bool(x.mean()<1-EPS and (x.mean(0)<1-EPS).sum()>=4 and
                               (x.mean(1)<1-EPS).sum()>len(x)/2 and x.max()<=1.02+EPS))


def main():
    s.require_authorization()
    assert s.read(s.ROOT/"runs/audit_cuda.json")["passed"]
    data = s.orig.acc.Data()
    all_origins = sorted(s.DEV+s.FUTURE)
    refs = {n:{o:np.load(s.PROJECT/p/f"{o}.npy", allow_pickle=False) for o in all_origins}
            for n,p in s.REFS.items()}
    hashes = {f"{p}/{o}.npy":s.sha(s.PROJECT/p/f"{o}.npy") for p in s.REFS.values() for o in all_origins}
    for o in all_origins:
        np.testing.assert_array_equal(s.frozen_gate(data.values[:o], o, refs["ungated_bestpure"][o]),
                                      refs["bestpure"][o])
    report = {}
    for name in s.RECIPES:
        predictions = {}
        for origin in all_origins:
            normal_members = []
            for seed in s.SEEDS:
                folder = (s.OLD if origin in s.DEV else s.ROOT)/f"runs/models/{name}/{seed}/{origin}"
                normal = np.load(folder/"step0100.npy", allow_pickle=False)
                normal_members.append(normal)
                out = s.ROOT/f"runs/final/{name}/normal/{seed}/{origin}.npy"
                out.parent.mkdir(parents=True, exist_ok=True)
                np.save(out, normal)
                composed = s.frozen_gate(data.values[:origin], origin,
                        refs["ungated_bestpure"][origin]+.525*(normal-refs["old_normal"][origin]))
                composed_out = s.ROOT/f"runs/final/{name}/{seed}/{origin}.npy"
                composed_out.parent.mkdir(parents=True, exist_ok=True)
                np.save(composed_out, composed)
            mean = np.mean(normal_members, axis=0)
            mean_out = s.ROOT/f"runs/final/{name}/normal/equal_average/{origin}.npy"
            mean_out.parent.mkdir(parents=True, exist_ok=True)
            np.save(mean_out, mean)
            raw = refs["ungated_bestpure"][origin]+.525*(mean-refs["old_normal"][origin])
            predictions[origin] = s.frozen_gate(data.values[:origin], origin, raw)
            assert np.isfinite(predictions[origin]).all() and (predictions[origin]>=0).all()
            out = s.ROOT/f"runs/final/{name}/equal_average/{origin}.npy"
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, predictions[origin])
            if origin in s.DEV:
                old = s.OLD/f"runs/development_mean/{name}_step100/{origin}.npy"
                np.testing.assert_array_equal(predictions[origin], np.load(old, allow_pickle=False))
            if origin == 1728:
                frame = pd.DataFrame(predictions[origin], columns=data.columns)
                frame.insert(0, "timestamp", data.timestamps[origin:origin+289])
                frame.to_csv(out.with_name("candidate.csv"), index=False)
                assert frame.shape == (289, 218)
        scores = {o: s.orig.acc.metrics(data.values[o:o+289], predictions[o]) for o in s.DEV+s.CONF}
        comparisons = {}
        for reference in ["bestpure", "pure9", "ungated_bestpure"]:
            ratios = {o:[scores[o][k]/s.orig.acc.metrics(data.values[o:o+289], refs[reference][o])[k]
                         for k in KEYS] for o in s.DEV+s.CONF}
            comparisons[reference] = {split:describe([ratios[o] for o in origins])
                for split,origins in {"DEV":s.DEV, "CONF":s.CONF, "sixfold":sorted(s.DEV+s.CONF)}.items()}
        report[name] = dict(metrics=scores, comparisons=comparisons,
                            fixed_priority=s.RECIPES.index(name)+1)
    s.write(s.ROOT/"runs/confirmation_results.json", dict(candidates=report, reference_sha256=hashes,
              frozen_sha256=s.sha(s.ROOT/"runs/frozen.json"), no_reselection=True))
    for name, row in report.items():
        print(name, row["comparisons"]["bestpure"]["sixfold"])


if __name__ == "__main__":
    main()
