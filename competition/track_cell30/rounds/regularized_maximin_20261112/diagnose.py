"""Attribute the frozen1439 error change; true-flow groups are diagnostic only."""

import json
from pathlib import Path

import numpy as np
import study

HERE=Path(__file__).resolve().parent


def main():
    report=study.core.read(HERE/"post_evaluation.json")
    assert report["prediction_sha256"]==study.core.sha(HERE/"post_predictions.npz")
    case=study.previous.load_cases((1439,))[1439]
    with np.load(HERE/"post_predictions.npz",allow_pickle=False) as data:q=data["weekday_probability_1439"].copy()
    y=case["y"];p=case["p"];n=y.size
    delta_abs=np.abs(q-y)-np.abs(p-y);delta_square=(q-y)**2-(p-y)**2
    before=np.sqrt(np.mean((p-y)**2));after=np.sqrt(np.mean((q-y)**2));minutes=case["minutes"]
    def row(name,mask):
        mask=np.broadcast_to(mask,y.shape)
        return {"name":name,"points":int(mask.sum()),"MAE_delta_units":float(delta_abs[mask].sum()/n),
            "RMSE_delta_units":float(delta_square[mask].sum()/n/(before+after))}
    slots=[("01-04",60,240),("04-07",240,420),("07-10",420,600),("10-14",600,840),
        ("14-17",840,1020),("17-20",1020,1200),("20-22",1200,1320)]
    times=[row(name,((minutes>=lo)&(minutes<hi))[:,None]) for name,lo,hi in slots]
    times.append(row("22-01",((minutes>=1320)|(minutes<60))[:,None]))
    flows=[row("<300k",y<3e5),row("300k-1m",(y>=3e5)&(y<1e6)),
        row("1m-3m",(y>=1e6)&(y<3e6)),row(">=3m",y>=3e6)]
    with np.load(HERE/"diagnostic/crossseries/inputs/1149.npz",allow_pickle=False) as data:names=data["columns"][:30].tolist()
    cells=[row(names[j],np.arange(30)[None,:]==j) for j in range(30)]
    total={"MAE_delta_units":float(delta_abs.mean()),"RMSE_delta_units":float(after-before)}
    for partition in (times,flows,cells):
        for key,value in total.items():assert abs(sum(r[key] for r in partition)-value)<1e-7
    output={"scope":"Already-frozen23/1439 label-conditional diagnosis only; true-flow bins are not deployable features. No retuning23. 1439 reused diagnostic.",
        "total":total,"time":times,"true_flow_diagnostic_only":flows,"cells":cells,
        "prediction_sha256":study.core.sha(HERE/"post_predictions.npz")}
    study.core.write(HERE/"diagnosis.json",output)
    print(json.dumps({"total":total,"worst_times_by_RMSE":sorted(times,key=lambda r:r["RMSE_delta_units"],reverse=True)[:3],
        "flow":flows,"worst_cells_by_RMSE":sorted(cells,key=lambda r:r["RMSE_delta_units"],reverse=True)[:4]}))


if __name__=="__main__":main()
