"""Fixed 2026-10-20 goal reference and transparent five-metric comparison."""
from pathlib import Path
import argparse,json,sys
import numpy as np
R=Path(__file__).resolve().parent;P=R.parent
sys.path.insert(0,str(P/'lstm_scratch'))
from lstm_lab.core import Data,metrics,sha
KEYS=['MAE','RMSE','MAPE','M3','M6'];DEV=[720,864,1008];CONF=[576,1152,1439];ALL=sorted(DEV+CONF)
BASE=P/'calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE'
TOL=1e-8

def verify_baseline():
    spec=json.loads((R/'baseline_registration.json').read_text(encoding='utf-8'))
    assert spec['current_baseline']==BASE.relative_to(P).as_posix()
    for rec in spec['baseline_predictions'].values():assert sha(P/rec['path'])==rec['sha256'],rec['path']
    return spec

def load(path):
    a=np.load(path,allow_pickle=False).astype(np.float64)
    if a.shape!=(289,217) or not np.isfinite(a).all() or (a<0).any():raise ValueError('Invalid forecast array')
    return a

def summarize_ratios(ratios):
    ratios=np.asarray(ratios,float)
    assert ratios.ndim==2 and ratios.shape[1]==5 and np.isfinite(ratios).all() and (ratios>=0).all()
    means=ratios.mean(0);wins=int((means<1-TOL).sum());windows=int((ratios.mean(1)<1-TOL).sum())
    gain=float(100*(1-ratios.mean()))
    eligible=bool(wins>=4 and windows>len(ratios)/2 and ratios.mean()<1-TOL and ratios.max()<=1.02+TOL)
    return dict(ratios=ratios.tolist(),mean_gain_percent=gain,metric_gain_percent=dict(zip(KEYS,(100*(1-means)).tolist())),
        metric_wins=wins,fold_wins=windows,worst_single_deterioration_percent=float(max(0,100*(ratios.max()-1))),
        eligible=eligible,one_percent_met=bool(eligible and gain>=1))

def evaluate(predictions,origins=DEV,reference=BASE):
    verify_baseline();data=Data();rr=[];folds=[]
    for o in origins:
        assert o in ALL
        p=predictions[o] if isinstance(predictions,dict) else load(Path(predictions)/f'{o}.npy')
        yy=data.values[o:o+289];m=metrics(yy,p);b=metrics(yy,load(Path(reference)/f'{o}.npy'))
        r=[m[k]/b[k] for k in KEYS];rr.append(r);folds.append(dict(origin=o,metrics=m,reference=b,ratios=r))
    return dict(**summarize_ratios(rr),folds=folds,reference=Path(reference).relative_to(P).as_posix(),
                baseline_registration_sha256=sha(R/'baseline_registration.json'))

def self_check():
    # Four wins alone is insufficient: guard both window spread and the fifth metric.
    yes=np.tile([.98,.99,.99,.99,1.001],(6,1));assert summarize_ratios(yes)['eligible']
    no=yes.copy();no[:,4]=1.03;assert not summarize_ratios(no)['eligible']
    no=np.ones((6,5));no[:2]=.9;no[2:]=1.001;assert not summarize_ratios(no)['eligible']
    assert not summarize_ratios(np.ones((6,5)))['eligible']
    assert summarize_ratios(np.full((6,5),.985))['one_percent_met']
    assert not summarize_ratios(np.full((6,5),.995))['one_percent_met']
    print('ACCEPTANCE_SELF_CHECK_PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-check',action='store_true');p.add_argument('--predictions',type=Path);p.add_argument('--stage',choices=['dev','all'],default='dev');args=p.parse_args()
    if args.self_check:self_check()
    elif args.predictions:print(json.dumps(evaluate(args.predictions,DEV if args.stage=='dev' else ALL),indent=2,ensure_ascii=False))
    else:p.error('Use --self-check or --predictions')
