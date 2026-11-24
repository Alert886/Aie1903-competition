"""Freeze the requested specialist and balanced pair; prepare artifact-tool input."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
ROOT=P.parents[2]
OS=[861,1150,1439,1728]

def score(y,p):
    e=abs(y-p)
    return np.array([e.mean(),np.sqrt((e*e).mean())]+[100*(e[k]/y[k]).mean() for k in [y>0,y>=1e4,y>=1e5]])

def main():
    out=P/'exports';out.mkdir(exist_ok=True)
    y=pd.read_csv(ROOT/'round66_grid273_sunday_protocol_20261104/weekday_train.csv').iloc[:,1:].to_numpy(float)
    template=pd.read_csv(ROOT/'track_grid273/rounds/weighted_r70_20261109/inputs/input/data/grid_test.csv',dtype=str)
    assert template.shape==(289,274) and template.iloc[:,1:].isna().all().all()
    q=np.load(P/'native_mixture.npz');a=np.load(P/'native_predictions.npz');t=np.load(ROOT/'track_grid273/rounds/weighted_r70_20261109/teammate_aligned.npz')
    official=np.array([127890.4981,553327.6034,512.4291,49.413,41.5171])
    team=np.array([127380.5978,553327.6034,512.4291,43.9719,40.5929])
    rank1_mask=39.5217
    def sp(o,alpha):
        cap=2.2*t[f'{o}_V12']
        return (1-alpha)*np.minimum(a[f'p_{o}'],cap)+alpha*np.minimum(q[f'b100000_{o}'],cap)
    trials=[];selected=None
    # Choose the smallest of four strengths meeting a heuristic 2% margin to the
    # current mask-100k leader in BOTH selection windows. No 1439-based selection.
    for alpha in [.25,.5,.75,1.]:
        estimates=[]
        for o in [861,1150]:
            yy=y[o-290:o-290+289]
            estimates.append(float(official[4]*score(yy,sp(o,alpha))[4]/score(yy,t[f'{o}_GPU1'])[4]))
        trials.append({'alpha':alpha,'fit_window_heuristic_mask100k':estimates})
        if selected is None and max(estimates)<=rank1_mask*.98:selected=alpha
    assert selected is not None,'No specialist qualifies for the stated heuristic selection rule'
    frozen={'specialist_alpha':selected,'specialist_target':'masked MAPE >=100000',
            'formula':'(1-alpha)*min(native_balanced,2.2*V12)+alpha*min(native_conditional_inverse_weighted_median_100000,2.2*V12)',
            'selection_windows':[861,1150],'selection_trials':trials,
            'selection_rule':'smallest strength with both fit-window ratio estimates <= current leader * 0.98',
            'leaderboard_reference_mask100k':rank1_mask,
            'estimate_is_not_official_score':True,'audit_window_previously_exposed':True,
            'balanced':'unchanged native_predictions p_1728; not a fresh refit',
            'specialist_tradeoff_authorized_by_user_request':True}
    (out/'pair_frozen.json').write_text(json.dumps(frozen,indent=2),encoding='utf8')
    candidates={'MASKED100K_SPECIALIST':{o:sp(o,selected) for o in OS},'BALANCED_NATIVE':{o:a[f'p_{o}'] for o in OS}}
    report={'metric_order':['MAE','RMSE','MAPE','masked_1e4','masked_1e5'],'normal_mape_reference':'GPU1 512.4291','candidates':{}}
    yy=np.concatenate([y[o-290:o-290+289] for o in OS[:-1]])
    bg=np.concatenate([t[f'{o}_GPU1'] for o in OS[:-1]])
    bb=score(yy,bg)
    payload=[];preds={}
    for name,byorigin in candidates.items():
        windows={}
        for o in OS[:-1]:
            yl=y[o-290:o-290+289];m=score(yl,byorigin[o]);base=score(yl,t[f'{o}_GPU1'])
            windows[str(o)]={'metrics':m.tolist(),'gain_gpu1_pct':(100*(1-m/base)).tolist()}
        m=score(yy,np.concatenate([byorigin[o] for o in OS[:-1]]));est=official*m/bb
        report['candidates'][name]={'windows':windows,'pooled_metrics':m.tolist(),'pooled_gain_gpu1_pct':(100*(1-m/bb)).tolist(),
            'heuristic_official_estimate_not_score':est.tolist(),'heuristic_gain_team_records_pct':(100*(1-est/team)).tolist(),
            'heuristic_gain_mask100k_rank1_pct':float(100*(1-est[4]/rank1_mask))}
        p=byorigin[1728];assert p.shape==(289,273) and np.isfinite(p).all() and p.min()>=0
        rows=[template.columns.tolist()]+[[stamp,*row.tolist()] for stamp,row in zip(template.iloc[:,0],p)]
        payload.append({'filename':f'grid273_{name}_20261114.csv','name':name,'rows':rows})
        for o,v in byorigin.items():preds[f'{name}_{o}']=v
    (out/'pair_payload.json').write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding='utf8')
    (out/'pair_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    np.savez_compressed(out/'pair_predictions.npz',**preds)
    print('specialist alpha',selected)
    for name,r in report['candidates'].items():
        print(name,'pooled gains',r['pooled_gain_gpu1_pct'],'estimated official',r['heuristic_official_estimate_not_score'],'vs leader %',r['heuristic_gain_mask100k_rank1_pct'])

if __name__=='__main__':main()
