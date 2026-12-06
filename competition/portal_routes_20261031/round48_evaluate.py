"""One score pass after the causal recipe and all forecasts have been frozen."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import OUT, OUTER, H
from round48_fit import METHODS


def main():
    assert not (OUT/'evaluation.json').exists(), 'Already evaluated; do not tune against these results.'
    plan=read(OUT/'plan.json');frozen=read(OUT/'frozen.json')
    names=['R45_style_causal_rebuild',*METHODS];ps={n:{} for n in names}
    for o in OUTER:
        record=read(OUT/f'predictions/{o}/fit.json')
        assert all(s+H<=o for s in record['mature_origins'])
        assert record['last_training_label']<o
        for n in names:
            path=OUT/f'predictions/{o}/{n}.npy'
            assert sha(path)==frozen['prediction_hashes'][f'{o}/{n}']
            ps[n][o]=np.load(path)
    # Full labels are read by this scoring stage only; fitting used truncated files.
    frame=pd.read_csv(ROOT/'data/cell30/cell_30_train.csv');y=frame.iloc[:,1:].to_numpy(float)
    truth=np.concatenate([y[o:o+H] for o in OUTER]);dates=pd.to_datetime(pd.concat([frame.iloc[o:o+H,0] for o in OUTER]))
    baseline=metrics(truth,np.concatenate([ps[names[0]][o] for o in OUTER]))
    rows=[];blocks=[];segments=[];bands=[];comparisons=[]
    for name in names:
        pred=np.concatenate([ps[name][o] for o in OUTER]);score=metrics(truth,pred)
        rows.append(dict(model=name,**dict(zip(METRICS,score))))
        counts=[]
        for o in OUTER:
            s=metrics(y[o:o+H],ps[name][o]);b=metrics(y[o:o+H],ps[names[0]][o])
            counts.append(int((s<b).sum()))
            blocks.append(dict(model=name,origin=o,**dict(zip(METRICS,s))))
        for label,lo,hi in [('00_06',0,6),('06_12',6,12),('12_18',12,18),('18_24',18,24)]:
            m=np.asarray((dates.dt.hour>=lo)&(dates.dt.hour<hi))
            segments.append(dict(model=name,clock=label,**dict(zip(METRICS,metrics(truth[m],pred[m])))))
        for by,source in [('actual',truth),('predicted',np.concatenate([ps[names[0]][o] for o in OUTER]))]:
            for label,lo,hi in [('below300k',0,3e5),('300k_to_1m',3e5,1e6),('above1m',1e6,np.inf)]:
                m=(source>=lo)&(source<hi);e=pred[m]-truth[m]
                bands.append(dict(model=name,grouping=by,band=label,count=int(m.sum()),
                    MAE=float(abs(e).mean()),RMSE=float(np.sqrt(np.mean(e*e))),bias=float(e.mean())))
        ratios=score/baseline;qualified=bool((score<baseline).sum()>=plan['min_improved_metrics'] and
            sum(n>=4 for n in counts)>=plan['min_four_metric_winning_blocks'] and max(ratios)<=plan['max_single_metric_ratio'])
        comparisons.append(dict(model=name,mean_ratio=float(ratios.mean()),mean_error_reduction_pct=float(100*(1-ratios.mean())),
            improved_metrics=int((score<baseline).sum()),improved_metrics_by_fold=counts,
            qualifies=qualified,reaches_one_point=bool(qualified and ratios.mean()<=plan['target_mean_ratio']),
            absolute_deltas=dict(zip(METRICS,score-baseline))))
        diagnostic=pd.DataFrame(pred,columns=frame.columns[1:]);diagnostic.insert(0,frame.columns[0],dates.to_numpy())
        diagnostic.to_csv(OUT/f'{name}_867rows_DIAGNOSTIC_NOT_SUBMISSION.csv',index=False)
    for filename,data in [('pooled_metrics.csv',rows),('fold_metrics.csv',blocks),('clock_metrics.csv',segments),('flow_diagnostics.csv',bands)]:
        pd.DataFrame(data).to_csv(OUT/filename,index=False)
    primary=next(r for r in comparisons if r['model']==plan['primary'])
    write(OUT/'evaluation.json',dict(pooled=rows,folds=blocks,comparisons=comparisons,primary=primary,
        recipe_fixed_before_outer_scoring=True,chronological=True,reference_is_rebuilt_method_not_official_weights=True,
        all_history_previously_exposed=True,weekend_generalization_proven=False,automatic_submission=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(comparisons).drop(columns='absolute_deltas').to_string(index=False))


if __name__=='__main__':main()
