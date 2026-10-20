"""Replay frozen subspace recipes, then one fixed historical confirmation."""
import numpy as np
import pandas as pd
import common as c

GLOBAL = c.P/"innovation_round_20261020/global_frozen.json"
OLD = c.P/"accuracy_seed_next/runs/objective_blend/equal_average"


def release():
    c.guard()
    record=c.read(GLOBAL)
    assert record["confirmation_authorized"]
    for name in ["protocol.json","source_registration.json","runs/frozen.json","confirm.py","confirm_native.py"]:
        path=c.ROOT/name
        assert record["files"][path.relative_to(c.P).as_posix()] == c.sha(path), name
    for item in c.read(c.ev.R/"goal_clarification.json")["goal_reference_predictions"].values():
        assert c.sha(c.P/item["path"]) == item["sha256"]
    return record


def main():
    release()
    verification=c.read(c.ROOT/"runs/native_verification_confirmation.json")
    assert verification["passed"] and verification["global_frozen_sha256"] == c.sha(GLOBAL)
    frozen=c.read(c.ROOT/"runs/frozen.json")
    rows=[]
    data=c.ev.Data()
    for recipe in frozen["selected"]:
        predictions={}
        files={}
        for o in c.ev.ALL+[1728]:
            g,d=c.design(o,recipe["method"])
            p=g+d@np.array(recipe["coefficients"])
            assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
            if o in c.DEV:
                rec=recipe["predictions"][str(o)]
                assert c.sha(c.P/rec["path"]) == rec["sha256"]
                np.testing.assert_array_equal(p,c.ev.load(c.P/rec["path"]))
            out=c.ROOT/"runs/final"/recipe["name"]/f"{o}.npy"
            out.parent.mkdir(parents=True,exist_ok=True)
            assert not out.exists()
            np.save(out,p)
            predictions[o]=p
            files[str(o)]=dict(path=out.relative_to(c.P).as_posix(),sha256=c.sha(out))
        folder=c.ROOT/"runs/final"/recipe["name"]
        csv=folder/"candidate_official.csv"
        assert not csv.exists()
        frame=pd.DataFrame(predictions[1728],columns=data.columns)
        frame.insert(0,"timestamp",data.timestamps[1728:1728+289].strftime("%Y-%m-%d %H:%M:%S"))
        frame.to_csv(csv,index=False,lineterminator="\n")
        check=pd.read_csv(csv,float_precision="round_trip")
        assert check.columns.tolist()==["timestamp",*data.columns] and check.shape==(289,218)
        np.testing.assert_array_equal(check.iloc[:,1:].to_numpy(),predictions[1728])
        results={}
        for key,base in [("current",c.ev.BASE),("target",OLD)]:
            results[key]={stage:c.ev.evaluate(predictions,origins,base) for stage,origins in
                          [("development",c.DEV),("confirmation",c.CONF),("all",c.ev.ALL)]}
        qualifies=all(results[key]["all"]["eligible"] for key in ["current","target"])
        row=dict(name=recipe["name"],recipe=recipe,**results,files=files,
                 official_csv=dict(path=csv.relative_to(c.P).as_posix(),sha256=c.sha(csv)),
                 qualifies_upgrade=qualifies,
                 cumulative_one_percent_met=bool(qualifies and results["target"]["all"]["mean_gain_percent"]>=1.))
        rows.append(row)
        print("SUBSPACE_CONFIRM",row["name"],row["current"]["all"]["mean_gain_percent"],
              row["target"]["all"]["mean_gain_percent"],row["current"]["all"]["metric_wins"],
              row["qualifies_upgrade"],row["cumulative_one_percent_met"],flush=True)
    c.write(c.ROOT/"runs/confirmation.json",dict(
        rows=rows,retained=next((row["name"] for row in rows if row["qualifies_upgrade"]),None),
        frozen_sha256=c.sha(c.ROOT/"runs/frozen.json"),global_frozen_sha256=c.sha(GLOBAL),
        coefficients_refit=False,historical_exploration=True,blind_test=False,
        official_submission=False))


if __name__ == "__main__":
    main()
