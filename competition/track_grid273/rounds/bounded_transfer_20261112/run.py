"""One bounded Grid273 blend. Reads weekday labels only; never runs old mains."""
from pathlib import Path
import hashlib
import json
import sys
import platform
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = HERE.parent / "weighted_r70_20261109"
R70 = ROOT / "round66_grid273_sunday_protocol_20261104"
NAMES = ("MAE", "RMSE", "MAPE", "MAPE_ge_10000", "MAPE_ge_100000")
DIRS = ("bounded_GPU1", "R8_lowflow_downward", "empirical_mask1e4", "empirical_mask1e5", "causal_median_head", "causal_mean_head")
ORIGINS = (861, 1150, 1439, 1728)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y, p):
    assert p.shape == y.shape and np.isfinite(p).all() and (p >= 0).all()
    e = np.abs(p - y)
    return np.array([e.mean(), np.sqrt(np.mean(e * e)), *[
        100 * np.mean(e[m] / y[m]) for m in (y > 0, y >= 1e4, y >= 1e5)
    ]])


def ramp(x, lo, hi):
    return np.clip((x-lo)/(hi-lo), 0, 1)


def main(trial02=False):
    plan = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
    out = HERE / "trial02" if trial02 else HERE
    out.mkdir(exist_ok=True)
    assert not (out / "frozen_coefficients.json").exists(), "Do not refit an audited recipe"
    extension = json.loads((HERE/"trial02_plan.json").read_text(encoding="utf-8")) if trial02 else None
    direction_names = extension["directions"] if trial02 else DIRS
    np.random.seed(plan["seed"])
    sources = [OLD / "teammate_aligned.npz", R70 / "empirical_fwd_cache.npz",
               HERE.parent / "absolute_targets_r70_20261109/results/heads.npz",
               R70 / "weekday_train.csv", OLD / "inputs/input/data/grid_test.csv"]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    weekday = pd.read_csv(sources[3], index_col=0, parse_dates=True)
    template = pd.read_csv(sources[4], index_col=0, parse_dates=True)
    assert len(weekday) == 1438 and len(template) == 289
    assert (weekday.index.dayofweek < 5).all() and weekday.columns.equals(template.columns)
    start = template.index[0] - pd.Timedelta(minutes=5*1728)
    banks, truth, target_index = {}, {}, {}
    # Loading only specified fwd arrays never decompresses Sunday cache members.
    with np.load(sources[0]) as team, np.load(sources[1]) as emp, np.load(sources[2]) as heads:
        for o in ORIGINS:
            a = team[f"{o}_R70"].astype(float)
            assert a.shape == (289, 273) and np.isfinite(a).all() and (a > 0).all()
            idx = pd.date_range(start + pd.Timedelta(minutes=5*o), periods=289, freq="5min")
            if o == 1728:
                assert idx.equals(template.index)
            else:
                assert idx.isin(weekday.index).all()
                truth[o] = weekday.loc[idx].to_numpy(float)
            target_index[o] = idx
            gpu = np.clip(team[f"{o}_GPU1"] - a, -.15*a, .15*a)
            low_gate = 1 - ramp(a, 1e4, 8e4)
            low = low_gate * np.clip(team[f"{o}_R8"] - a, -.995*a, 0)
            mid1 = ramp(a, 3e3, 1.5e4) * (1-ramp(a, 1.2e5, 4e5))
            mid2 = ramp(a, 3e4, 1e5) * (1-ramp(a, 5e5, 1.2e6))
            mask1 = mid1 * np.clip(emp[f"{o}_masked1e4"] - a, -.20*a, .20*a)
            mask2 = mid2 * np.clip(emp[f"{o}_masked1e5"] - a, -.20*a, .20*a)
            med = ramp(a, 1.2e5, 4e5) * np.clip(heads[f"fwd_{o}_median_head"] - a, -.20*a, .20*a)
            mean = ramp(a, 5e5, 1.5e6) * np.clip(heads[f"fwd_{o}_mean_head"] - a, -.20*a, .20*a)
            if trial02:
                center = team[f"{o}_GPU1"].astype(float)
                lo = low_gate * np.clip(team[f"{o}_R8"] - center, -.995*center, 0)
                m1 = mid1 * np.clip(emp[f"{o}_masked1e4"] - center, -.20*center, .20*center)
                m2 = mid2 * np.clip(emp[f"{o}_masked1e5"] - center, -.20*center, .20*center)
                mh = ramp(a, 1.2e5, 4e5) * np.clip(heads[f"fwd_{o}_median_head"] - center, -.20*center, .20*center)
                ah = ramp(a, 5e5, 1.5e6) * np.clip(heads[f"fwd_{o}_mean_head"] - center, -.20*center, .20*center)
                bias_mid = ramp(a, 2e4, 8e4) * (1-ramp(a, 5e5, 1.2e6)) * .03*center
                bias_high = ramp(a, 5e5, 1.5e6) * .03*center
                banks[o] = center, np.stack([lo,m1,m2,mh,ah,bias_mid,bias_high],axis=-1)
            else:
                banks[o] = a, np.stack([gpu, low, mask1, mask2, med, mean], axis=-1)
    formal_ref = pd.read_csv(OLD / "inputs/input/r70.csv", index_col=0, float_precision="round_trip")
    if not trial02:
        np.testing.assert_allclose(banks[1728][0], formal_ref.to_numpy(float), rtol=0, atol=1e-7)
    official_gpu = pd.read_csv(OLD / "inputs/grid273_R70_GPU_GUARDED.csv", index_col=0, float_precision="round_trip")
    # The raw GPU parent is verified separately; clipping is explicitly a new direction.
    with np.load(sources[0]) as team:
        np.testing.assert_allclose(team["1728_GPU1"], official_gpu.to_numpy(float), rtol=0, atol=1e-7)
    if trial02:
        np.testing.assert_allclose(banks[1728][0], official_gpu.to_numpy(float), rtol=0, atol=1e-7)
    baselines = {o: metrics(truth[o], banks[o][0]) for o in truth}
    weights = np.array(plan["objective_weights"])
    cap = np.array(plan["coefficient_caps"])
    bounds = extension["bounds"] if trial02 else list(zip(np.zeros(6), cap))

    def values(w, o):
        a, d = banks[o]
        return a + d @ w

    def normalized(w):
        return np.stack([metrics(truth[o], values(w, o))/baselines[o] for o in plan["fit_origins"]])

    def objective(w):
        risks = normalized(w) @ weights
        temperature = .015
        hi = risks.max()
        return hi + temperature * np.log(np.mean(np.exp((risks-hi)/temperature))) + plan["regularization"] * (w@w)

    result = minimize(objective, np.zeros(len(bounds)), method="SLSQP", bounds=bounds,
                      constraints=[{"type":"ineq", "fun":lambda w: (1-normalized(w)).ravel()}],
                      options={"maxiter":180, "ftol":1e-11})
    frozen = {"names":list(direction_names), "weights":result.x.tolist(), "optimizer_success":bool(result.success),
              "message":str(result.message), "iterations":int(result.nit), "plan_sha256":digest(HERE/"plan.json"),
              "extension_plan_sha256":digest(HERE/"trial02_plan.json") if trial02 else None,
              "source_sha256":hashes, "frozen_before_candidate_audit_metric_calculation":True,
              "audit_truth_and_parent_baseline_accessed_before_fit":True,
              "audit_history":"1439 is reused historically and, for trial02, was also inspected in trial01; not a blind holdout"}
    (out / "frozen_coefficients.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    report = {"environment":{"python":platform.python_version(), "numpy":np.__version__, "pandas":pd.__version__, "scipy":scipy.__version__},
              "windows":{}, "legacy_holdout_exposure":True, "new_sunday_label_access":False}
    for o in truth:
        score = metrics(truth[o], values(result.x, o))
        report["windows"][str(o)] = {"baseline":dict(zip(NAMES,baselines[o])), "candidate":dict(zip(NAMES,score)),
          "gain_pct":dict(zip(NAMES,100*(1-score/baselines[o]))),
          "all_five_non_degrading":bool(np.all(score<=baselines[o]*(1+1e-9))),
          "begin":str(target_index[o][0]), "end":str(target_index[o][-1])}
    pooled_y = np.concatenate([truth[o] for o in truth])
    pooled_base = metrics(pooled_y, np.concatenate([banks[o][0] for o in truth]))
    pooled_new = metrics(pooled_y, np.concatenate([values(result.x,o) for o in truth]))
    report["pooled"]={"baseline":dict(zip(NAMES,pooled_base)), "candidate":dict(zip(NAMES,pooled_new)),
                      "gain_pct":dict(zip(NAMES,100*(1-pooled_new/pooled_base))),
                      "note":"Three consecutive disjoint 289-row windows; pooled is descriptive and includes fitting windows."}
    pred = values(result.x,1728)
    assert np.isfinite(pred).all() and (pred>=0).all()
    report["formal_delta"]={"mean_absolute":float(np.abs(pred-banks[1728][0]).mean()),
       "max_absolute":float(np.abs(pred-banks[1728][0]).max()), "max_relative":float(np.max(np.abs(pred/banks[1728][0]-1)))}
    np.savez_compressed(out/"frozen_predictions.npz", **{f"{o}_candidate":values(result.x,o) for o in ORIGINS})
    payload={"columns":["timestamp",*template.columns], "rows":[[str(t),*row.tolist()] for t,row in zip(template.index,pred)]}
    (out/"csv_values.json").write_text(json.dumps(payload,separators=(",",":")),encoding="utf-8")
    (out/"validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({"fit":frozen,"validation":report},indent=2))


if __name__ == "__main__":
    main(trial02="--trial02" in sys.argv)
