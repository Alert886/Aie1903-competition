"""Post-rejection loss attribution; no coefficients, gates or models are selected."""

import numpy as np
import study

HERE,core=study.HERE,study.core


def attribution(y,p,q,mask):
    error=p-y;after=q-y
    absolute=abs(after)-abs(error)
    squared=after**2-error**2
    positive=y>0
    relative=np.zeros_like(y);relative[positive]=absolute[positive]/y[positive]
    denominator=(abs(error[positive])/y[positive]).sum()
    return {"points":int(mask.sum()),
        "MAE_contribution_change_pct":float(100*absolute[mask].sum()/abs(error).sum()),
        "SSE_contribution_change_pct":float(100*squared[mask].sum()/(error**2).sum()),
        "MAPE_contribution_change_pct":float(100*relative[mask].sum()/denominator)}


def main():
    path=HERE/"rejection_attribution.json"
    if path.exists():raise FileExistsError(path)
    report=core.read(HERE/"evaluation.json")
    assert report["1439_scored"] and not report["offline_gate_passed"]
    assert core.read(HERE/"selection.json")["identity"]==study.identity()
    cases=study.previous.load_cases(core.ORIGINS)
    with np.load(study.cisco.HERE/"inputs/861.npz",allow_pickle=False) as data:
        columns=data["columns"].tolist()
    rows={}
    with np.load(HERE/"predictions.npz",allow_pickle=False) as predictions:
        for origin,c in cases.items():
            y,p=c["y"],c["p"];q=predictions[f"weekday_probability_{origin}"]
            lead=np.arange(289)[:,None]
            minutes=np.asarray(c["minutes"])[:,None]
            flow_masks={"<300k":y<3e5,"300k-1m":(y>=3e5)&(y<1e6),
                        "1m-3m":(y>=1e6)&(y<3e6),">=3m":y>=3e6}
            lead_masks={"0-127":np.broadcast_to(lead<128,y.shape),
                        "128-255":np.broadcast_to((lead>=128)&(lead<256),y.shape),
                        "256-288":np.broadcast_to(lead>=256,y.shape)}
            phase_masks={f"{lo//60:02d}-{hi//60:02d}":np.broadcast_to((minutes>=lo)&(minutes<hi),y.shape)
                         for lo,hi in [(60,240),(240,420),(420,600),(600,840),(840,1020),(1020,1200),(1200,1320)]}
            phase_masks["22-01"]=np.broadcast_to((minutes>=1320)|(minutes<60),y.shape)
            cell_masks={str(name):np.broadcast_to(np.arange(30)[None]==i,y.shape) for i,name in enumerate(columns)}
            entry={"overall":attribution(y,p,q,np.ones(y.shape,dtype=bool))}
            for name,masks in [("native_AR_chunks",lead_masks),("eight_time_phases",phase_masks),("true_flow_diagnostic_only",flow_masks),("cells",cell_masks)]:
                assert np.all(np.stack(list(masks.values())).sum(axis=0)==1)
                entry[name]={k:attribution(y,p,q,m) for k,m in masks.items()}
                for metric in ["MAE_contribution_change_pct","SSE_contribution_change_pct","MAPE_contribution_change_pct"]:
                    assert abs(sum(r[metric] for r in entry[name].values())-entry["overall"][metric])<1e-10
            rows[str(origin)]=entry
    core.write(path,{"purpose":"Post-rejection diagnostic only; not used to refitTrial14 or change its decision",
        "metric_sign":"Positivecontribution=lossworse;sumacrossgroups reproducesoverall relativeerrorchange. SSEchange isnotRMSEchange.",
        "true_flow_not_a_prediction_feature":True,"sunday_scored":False,
        "evaluation_sha256":core.sha(HERE/"evaluation.json"),"rows":rows})
    print(core.json.dumps({"1439_chunks":rows["1439"]["native_AR_chunks"],"1439_flow":rows["1439"]["true_flow_diagnostic_only"],
        "1439_top_SSE_cells":sorted(rows["1439"]["cells"].items(),key=lambda x:x[1]["SSE_contribution_change_pct"],reverse=True)[:5]}),flush=True)


if __name__=="__main__":main()
