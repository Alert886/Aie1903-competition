"""Independent NumPy DEV metrics and source/output hash audit."""
import numpy as np
import pandas as pd
import runner as r

KEYS=["MAE","RMSE","MAPE","M3","M6"]
EPS=1e-8


def metric(y,p):
    error=np.abs(y-p)
    result=[error.mean(),np.sqrt(np.square(y-p).mean()),(error/y).mean()*100]
    for threshold in [300000,1000000]:
        mask=y>=threshold
        result.append((error[mask]/y[mask]).mean()*100)
    return np.asarray(result)


def main():
    reg=r.guard()
    data=pd.read_csv(r.PROJECT/"lstm_scratch/data/cell_217_train.csv",nrows=1297).iloc[:,1:].to_numpy(np.float64)
    rows=r.read(r.ROOT/"runs/all_dev_results.json")
    frozen=r.read(r.ROOT/"runs/frozen.json")
    validations=[]
    for row in rows:
        ratios={}
        for reference in ["current_pure","pure9","matched_zero"]:
            path=r.PROJECT/r.REFS[reference] if reference!="matched_zero" else r.ROOT/f"runs/final/iid_shape_zero_step{row['step']}/equal_average"
            values=[]
            for origin in r.DEV:
                p=np.load(r.ROOT/f"runs/final/{row['id']}/equal_average/{origin}.npy",allow_pickle=False)
                q=np.load(path/f"{origin}.npy",allow_pickle=False)
                y=data[origin:origin+289]
                values.append(metric(y,p)/metric(y,q))
                np.testing.assert_allclose(metric(y,p),[row["metrics"][str(origin)][k] for k in KEYS],rtol=1e-12,atol=1e-9)
            ratios[reference]=np.asarray(values)
            np.testing.assert_allclose(values,row["comparisons"][reference]["ratios"],rtol=1e-12,atol=1e-12)
        x=ratios["current_pure"]
        c=ratios["matched_zero"]
        good=bool(not row["diagnostic_only"] and x.mean()<1-EPS and (x.mean(0)<1-EPS).sum()>=4 and
            (x.mean(1)<1-EPS).sum()>=2 and x.max()<=1.02+EPS and c.mean()<1-EPS and (c.mean(1)<1-EPS).sum()>=2)
        assert good==row["qualifies"]
        validations.append(dict(id=row["id"],qualifies=good))
    selected=sorted([x for x in rows if x["qualifies"]],key=lambda x:(
        -x["comparisons"]["current_pure"]["improved_metrics"],x["comparisons"]["current_pure"]["mean_ratio"],
        x["comparisons"]["current_pure"]["worst_ratio"],x["step"]))[:1]
    assert [x["id"] for x in selected]==[x["id"] for x in frozen["candidates"]]
    cuda=r.read(r.ROOT/"runs/audit_cuda.json")
    for row in cuda["rows"]:
        f=r.folder(row["recipe"],row["seed"],row["origin"])
        assert r.sha(f/f"step{row['step']:04}.pt")==row["checkpoint_sha256"]
        assert r.sha(f/f"step{row['step']:04}.npy")==row["prediction_sha256"]
    # Attribution needs exactly matched initial weights, sample and dropout streams.
    for origin in r.DEV:
        for seed in r.SEEDS:
            a=r.read(r.folder("iid_shape_zero",seed,origin)/"complete.json")
            b=r.read(r.folder("iid_dilate10",seed,origin)/"complete.json")
            for key in ["initial_sha256","sampler_sha256","dropout_rng_sha256"]:
                assert a[key]==b[key]
    r.write(r.ROOT/"runs/independent_audit.json",dict(passed=True,rows=validations,checkpoint_hashes_verified=len(cuda["rows"]),
        reference_comparisons=12,matched_streams=9,CONF_read=False,
        frozen_sha256=r.sha(r.ROOT/"runs/frozen.json"),results_sha256=r.sha(r.ROOT/"runs/all_dev_results.json")))
    print("INDEPENDENT_DEV_AUDIT_PASS",len(rows),len(cuda["rows"]))


if __name__=="__main__":
    main()
