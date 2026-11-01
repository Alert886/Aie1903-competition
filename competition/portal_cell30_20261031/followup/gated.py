"""Post-confirmation exploratory follow-up. Reused CHECK is NOT a blind holdout."""
import sys,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *

OUT=Path(__file__).resolve().parent/'runs'
PRED=ROOT/'runs/predictions'
def load(name,o):return np.load(PRED/f'{name}_{o}.npy')
def prediction(o,recipe):
    b=load('foundation',o);p=load('lstm',o)
    gate=b/(b+recipe['threshold'])
    delta=np.clip(gate*(p-b),-.5*b,.5*b)
    mixed=b+recipe['alpha']*delta
    return .995*np.expm1(.95*np.log1p(mixed)+.05*np.log1p(load('seasonal',o)))

def main():
    data=Data();OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'result.json').exists():raise FileExistsError('Follow-up already evaluated')
    registration=dict(reason='First frozen fusion failed confirmation, mainly MAPE; reuse old predicted-level bounded residual gate.',
        status='Exploratory after original CHECK was viewed; reused historical confirmation is not blind.',
        choice_origins=DEV,report_origins=CHECK,
        thresholds=[3e5,1e6],alphas=[.1,.25,.5,.75],
        source=sha(__file__),base_frozen=sha(ROOT/'runs/frozen.json'))
    write_json(OUT/'registration.json',registration)
    refs=[score(data,o,load('foundation',o)) for o in DEV];rows=[]
    for tau,alpha in itertools.product(registration['thresholds'],registration['alphas']):
        recipe={'threshold':tau,'alpha':alpha}
        s=[score(data,o,prediction(o,recipe)) for o in DEV]
        rows.append(dict(recipe=recipe,**relative(s,refs)))
    eligible=[r for r in rows if r['gain_percent']>0 and r['metric_wins']>=4 and r['fold_wins']>=2 and r['worst_metric_regression_percent']<=2]
    if not eligible:
        write_json(OUT/'dev_rejected.json',rows);print('NO_DEV_QUALIFIER');return
    winner=max(eligible,key=lambda r:r['gain_percent'])
    write_json(OUT/'frozen.json',dict(winner=winner,dev_ranking=rows))
    comparisons={}
    for phase,origins in [('development',DEV),('reused_confirmation',CHECK),('all_six',sorted(DEV+CHECK))]:
        comparisons[phase]=relative([score(data,o,prediction(o,winner['recipe'])) for o in origins],
                                   [score(data,o,load('foundation',o)) for o in origins])
    q=comparisons['all_six'];c=comparisons['reused_confirmation']
    accepted=q['gain_percent']>0 and q['metric_wins']>=4 and q['fold_wins']>=4 and q['worst_metric_regression_percent']<=2
    result=dict(registration=registration,frozen=winner,comparisons=comparisons,
                qualifies_historical=accepted,confirmation_mean_improves=c['gain_percent']>0,
                warning='Historical exploratory evidence only; first independent holdout failed and was not erased.')
    export_csv(data,prediction(FINAL,winner['recipe']),OUT/'gated_fusion_candidate.csv')
    for o in sorted(DEV+CHECK+[FINAL]):np.save(OUT/f'prediction_{o}.npy',prediction(o,winner['recipe']))
    write_json(OUT/'result.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
