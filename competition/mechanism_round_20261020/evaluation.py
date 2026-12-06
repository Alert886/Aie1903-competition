"""Current-release reference and fixed acceptance gates for mechanism research."""
from pathlib import Path
import json
import sys
import numpy as np

R=Path(__file__).resolve().parent
P=R.parent
sys.path.insert(0,str(P/"lstm_scratch"))
from lstm_lab.core import Data, metrics, sha

KEYS=["MAE","RMSE","MAPE","M3","M6"]
DEV=[720,864,1008]
CONF=[576,1152,1439]
ALL=sorted(DEV+CONF)
BASE=P/"foundation_subspace_20261020/runs/final/matched_mean_exclude_M6"
TARGET=P/"accuracy_seed_next/runs/objective_blend/equal_average"
TOL=1e-8


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path,value):
    path=Path(path)
    assert not path.exists(),path
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def verify_baseline():
    spec=read(R/"baseline_registration.json")
    assert spec["current_baseline"]==BASE.relative_to(P).as_posix()
    for item in spec["baseline_predictions"].values():
        assert sha(P/item["path"])==item["sha256"],item["path"]
    return spec


def load(path):
    a=np.load(path,allow_pickle=False).astype(float)
    assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all(),path
    return a


def summarize_ratios(ratios):
    rr=np.asarray(ratios,dtype=float)
    assert rr.ndim==2 and rr.shape[1]==5 and np.isfinite(rr).all()
    means=rr.mean(0)
    wins=int((means<1-TOL).sum())
    windows=int((rr.mean(1)<1-TOL).sum())
    eligible=bool(wins>=4 and windows>len(rr)/2 and rr.mean()<1-TOL and rr.max()<=1.02+TOL)
    return dict(ratios=rr.tolist(),mean_gain_percent=float(100*(1-rr.mean())),
                metric_gain_percent=dict(zip(KEYS,(100*(1-means)).tolist())),
                metric_wins=wins,fold_wins=windows,eligible=eligible,
                worst_single_deterioration_percent=float(max(0,100*(rr.max()-1))))


def evaluate(predictions,origins=DEV,reference=BASE):
    verify_baseline()
    data=Data()
    ratios=[]
    folds=[]
    for o in origins:
        assert o in ALL
        p=predictions[o] if isinstance(predictions,dict) else load(Path(predictions)/f"{o}.npy")
        y=data.values[o:o+289]
        m=metrics(y,p)
        b=metrics(y,load(Path(reference)/f"{o}.npy"))
        r=[m[k]/b[k] for k in KEYS]
        ratios.append(r)
        folds.append(dict(origin=o,metrics=m,reference=b,ratios=r))
    return dict(**summarize_ratios(ratios),folds=folds,reference=Path(reference).relative_to(P).as_posix(),
                baseline_registration_sha256=sha(R/"baseline_registration.json"))


if __name__=="__main__":
    prior=read(P/"innovation_round_20261020/final_audit.json")
    selected=prior["selected"]
    assert prior["passed"] and selected["name"]=="matched_mean_exclude_M6"
    for item in selected["predictions"].values():
        assert sha(P/item["path"])==item["sha256"]
    write(R/"baseline_registration.json",dict(
        current_baseline=BASE.relative_to(P).as_posix(),
        baseline_predictions=selected["predictions"],data=Data().fingerprint,
        prior_audit_sha256=sha(P/"innovation_round_20261020/final_audit.json"),
        prior_cumulative_gain_percent=selected["target"]["all"]["mean_gain_percent"],
        development=DEV,confirmation=CONF,
        target="Incremental improvement against latest released candidate; 4 means, majority windows, 2% per-fold-per-metric guard.",
        historical_exploration=True,blind_test=False,official_submission=False))
    print("CURRENT_BASELINE_REGISTERED",sha(R/"baseline_registration.json"))
