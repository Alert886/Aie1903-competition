"""DEV-only selection followed by explicitly authorized fixed confirmation."""
import argparse
import numpy as np
import pandas as pd
import runner as r

KEYS=["MAE","RMSE","MAPE","M3","M6"]
EPS=1e-8


def describe(ratios):
    x=np.asarray(ratios,dtype=np.float64)
    return dict(ratios=x.tolist(),mean_ratio=float(x.mean()),mean_gain_percent=float(100*(1-x.mean())),
        metric_gain_percent=dict(zip(KEYS,(100*(1-x.mean(0))).tolist())),
        improved_metrics=int((x.mean(0)<1-EPS).sum()),winning_windows=int((x.mean(1)<1-EPS).sum()),
        worst_ratio=float(x.max()),worst_regression_percent=float(100*(x.max()-1)),
        qualifies=bool(x.mean()<1-EPS and (x.mean(0)<1-EPS).sum()>=4 and
                       (x.mean(1)<1-EPS).sum()>len(x)/2 and x.max()<=1.02+EPS))


def gate(prefix,origin,pred):
    assert len(prefix)==origin
    rows=np.arange(origin-288,origin)
    z=np.clip(np.log(prefix[rows])-np.log(prefix[rows-288]),-np.log(3),np.log(3))
    block=((rows%288)*6)//288
    v=np.stack([np.minimum(.5*z[block==b].var(0),1.) for b in range(6)])
    future=(((origin+np.arange(289))%288)*6)//288
    factor=np.exp(np.clip(-.1*v[future]*300000/(pred+300000),-np.log(1.5),0.))*1.0045
    return pred*factor


def compose(data,origin,normal,refs):
    raw=refs["old7525"]+.525*(normal-refs["old_normal"])
    pred=gate(data.values[:origin],origin,raw)
    assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
    return pred


def export(recipe,step,origins):
    data=r.acc.Data()
    candidate=f"{recipe}_step{step}"
    scores={}
    hashes={}
    for origin in origins:
        refs={name:np.load(r.PROJECT/path/f"{origin}.npy",allow_pickle=False) for name,path in r.REFS.items()}
        hashes.update({f"{path}/{origin}.npy":r.sha(r.PROJECT/path/f"{origin}.npy") for path in r.REFS.values()})
        normals=[]
        for seed in r.SEEDS:
            normal=np.load(r.folder(recipe,seed,origin)/f"step{step:04}.npy",allow_pickle=False)
            normals.append(normal)
            for sub,pred in [(f"normal/{seed}",normal),(str(seed),compose(data,origin,normal,refs))]:
                path=r.ROOT/f"runs/final/{candidate}/{sub}/{origin}.npy"
                path.parent.mkdir(parents=True,exist_ok=True)
                np.save(path,pred)
        normal=np.mean(normals,axis=0)
        pred=compose(data,origin,normal,refs)
        for sub,p in [("normal/equal_average",normal),("equal_average",pred)]:
            path=r.ROOT/f"runs/final/{candidate}/{sub}/{origin}.npy"
            path.parent.mkdir(parents=True,exist_ok=True)
            np.save(path,p)
        if origin==1728:
            frame=pd.DataFrame(pred,columns=data.columns)
            frame.insert(0,"timestamp",data.timestamps[origin:origin+289])
            assert frame.shape==(289,218)
            frame.to_csv(r.ROOT/f"runs/final/{candidate}/equal_average/candidate.csv",index=False)
        else:
            scores[origin]=r.acc.metrics(data.values[origin:origin+289],pred)
    return scores,hashes


def comparisons(scores,reference,origins,data):
    ratios=[]
    for o in origins:
        p=np.load(reference/f"{o}.npy",allow_pickle=False)
        baseline=r.acc.metrics(data.values[o:o+289],p)
        ratios.append([scores[o][k]/baseline[k] for k in KEYS])
    return describe(ratios)


def select():
    r.guard()
    assert r.read(r.ROOT/"runs/audit_cuda.json")["passed"]
    assert not (r.ROOT/"runs/frozen.json").exists(),"Selection already frozen"
    data=r.acc.Data()
    reg=r.read(r.ROOT/"runs/registration.json")
    for name,digest in reg["reference_DEV_hashes"].items():
        assert r.sha(r.PROJECT/name)==digest
    rows=[]
    for recipe in r.protocol()["recipes"]:
        for step in r.STEPS:
            scores,hashes=export(recipe["id"],step,r.DEV)
            comp={key:comparisons(scores,r.PROJECT/r.REFS[key],r.DEV,data) for key in ["current_pure","pure9"]}
            control=r.ROOT/f"runs/final/stochastic_zero_step{step}/equal_average"
            comp["matched_zero"]=comparisons(scores,control,r.DEV,data)
            attribution=comp["matched_zero"]["mean_ratio"]<1-EPS and comp["matched_zero"]["winning_windows"]>=2
            row=dict(id=f"{recipe['id']}_step{step}",recipe=recipe["id"],step=step,
                diagnostic_only=not recipe["eligible"],metrics=scores,comparisons=comp,reference_sha256=hashes,
                qualifies=bool(recipe["eligible"] and comp["current_pure"]["qualifies"] and attribution))
            rows.append(row)
    eligible=sorted([x for x in rows if x["qualifies"]],key=lambda x:(
        -x["comparisons"]["current_pure"]["improved_metrics"],x["comparisons"]["current_pure"]["mean_ratio"],
        x["comparisons"]["current_pure"]["worst_ratio"],x["step"]))
    r.write(r.ROOT/"runs/all_dev_results.json",rows)
    selected=eligible[:1]
    predictions={p.relative_to(r.PROJECT).as_posix():r.sha(p) for row in selected for o in r.DEV
        for p in [r.ROOT/f"runs/final/{row['id']}/equal_average/{o}.npy"]}
    r.write(r.ROOT/"runs/frozen.json",dict(status="selected" if selected else "empty",candidates=selected,
        CONF_read=False,protocol_sha256=r.sha(r.ROOT/"protocol.json"),
        registration_sha256=r.sha(r.ROOT/"runs/registration.json"),DEV_results_sha256=r.sha(r.ROOT/"runs/all_dev_results.json"),
        frozen_DEV_prediction_hashes=predictions))
    print({x["id"]:{k:v["mean_gain_percent"] for k,v in x["comparisons"].items()} for x in rows})
    print("FROZEN", [x["id"] for x in selected])


def confirm():
    r.guard(confirmation=True)
    assert r.read(r.ROOT/"runs/audit_confirmation_cuda.json")["passed"]
    recipes,steps=r.confirmation_jobs()
    step=steps[0]
    data=r.acc.Data()
    results={}
    origins=sorted(r.DEV+r.CONF)
    for recipe in recipes:
        scores,hashes=export(recipe["id"],step,origins+[1728])
        comp={}
        for split,oo in [("DEV",r.DEV),("CONF",r.CONF),("sixfold",origins)]:
            comp[split]={key:comparisons(scores,r.PROJECT/r.REFS[key],oo,data) for key in ["current_pure","pure9"]}
            comp[split]["matched_zero"]=comparisons(scores,r.ROOT/f"runs/final/stochastic_zero_step{step}/equal_average",oo,data)
        results[recipe["id"]]=dict(step=step,metrics=scores,comparisons=comp,reference_sha256=hashes)
    r.write(r.ROOT/"runs/confirmation_results.json",dict(candidates=results,no_reselection=True,
        frozen_sha256=r.sha(r.ROOT/"runs/frozen.json")))
    print({k:v["comparisons"]["sixfold"] for k,v in results.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["select","confirm"])
    args=parser.parse_args()
    globals()[args.mode]()
