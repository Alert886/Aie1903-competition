"""Fixed Cell30 outer-weight transfer to explicitly mapped Grid273 components."""
from pathlib import Path
import csv,json,platform
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent;R=P.parent
BAL=R/'balanced_transfer_20261115';MULTI=R/'multifamily_6origin_20261115';BASE=R/'all5_1pct_and_rank1_20261114'

def score(y,p):
    e=abs(y-p)
    return np.array([e.mean(),np.sqrt(np.mean(e*e)),*[100*np.mean(e[m]/y[m]) for m in [y>0,y>=1e4,y>=1e5]]])

def main():
    plan=json.loads((P/'PLAN.json').read_text());w=np.array([c['weight'] for c in plan['components']])
    assert (w>=0).all() and abs(w.sum()-1)<1e-12
    with (BASE/'exports/grid273_BALANCED_NATIVE_20261114.csv').open(encoding='utf8',newline='') as f:template=list(csv.reader(f))
    assert len(template)==290 and all(len(row)==274 for row in template)
    cols=template[0];times=[r[0] for r in template[1:]]
    with (BAL/'inputs/weekday_train.csv').open(encoding='utf8',newline='') as f:assert next(csv.reader(f))==cols
    anchor=np.load(BAL/'inputs/balanced_parent.npz');multi=np.load(MULTI/'final_frozen_predictions.npz');qbank=np.load(BASE/'volume_predictions.npz')
    levels=qbank['levels'];qi=np.flatnonzero(np.isclose(levels,.5,rtol=0,atol=1e-12));assert len(qi)==1
    qi=int(qi[0]);meta=json.loads((BASE/'volume_result.json').read_text())
    preds={};sources={};diagnostic={}
    for o in [861,1150,1439,1728]:
        assert meta['provenance'][str(o)]['max_training_row_original']==o-1
        a=anchor[f'p_{o}'].astype(float);b=multi[f'final_{o}'].astype(float);q=qbank[f'q_uniform_{o}']
        c=q[qi].astype(float);arr=np.stack([a,b,c]);assert arr.shape==(3,289,273)
        assert np.isfinite(arr).all() and (arr>=0).all()
        mixed=np.einsum('i,ihg->hg',w,arr)
        assert np.isfinite(mixed).all() and (mixed>=0).all()
        preds[f'prediction_{o}']=mixed
        for n,p in zip(['balanced_native','multifamily','chronos_uniform_raw_ft_q50'],arr):sources[f'{n}_{o}']=p
    assert np.array_equal(sources['balanced_native_1728'],np.array([row[1:] for row in template[1:]],float))
    with (MULTI/'exports/grid273_MULTIFAMILY_6ORIGIN_TRI_GUARDED_20261115.csv').open(encoding='utf8',newline='') as f:multicsv=list(csv.reader(f))
    assert multicsv[0]==cols and [r[0] for r in multicsv[1:]]==times
    assert np.array_equal(sources['multifamily_1728'],np.array([r[1:] for r in multicsv[1:]],float))
    # Diagnose only after freezing exact source mapping/weights; no selection follows.
    (P/'frozen_mapping.json').write_text(json.dumps({'weights':w.tolist(),'native_quantile_index':qi,'native_quantile':float(levels[qi]),'origin':1728,
        'source_model_variant':'Chronos2 uniform weekday raw/1e6 fullFT with calendar covariates',
        'chronos_prefix_metadata':{str(o):{'max_training_label':o-1,'min_training_label':290} for o in [861,1150,1439,1728]},
        'original_inherited_pipeline_fully_reaudited':False,'frozen_before_current_historical_diagnostics':True},indent=2))
    df=pd.read_csv(BAL/'inputs/weekday_train.csv');y=df.iloc[:,1:].to_numpy(float)
    assert y.shape==(1438,273) and str(df.iloc[0,0]).startswith('2024-12-02')
    for o in [861,1150,1439]:
        yy=y[o-290:o-290+289];m=score(yy,preds[f'prediction_{o}'])
        ba=score(yy,sources[f'balanced_native_{o}']);mu=score(yy,sources[f'multifamily_{o}'])
        diagnostic[str(o)]={'metrics':m.tolist(),'gain_balanced_native_pct':(100*(1-m/ba)).tolist(),'gain_multifamily_pct':(100*(1-m/mu)).tolist()}
    yy=np.concatenate([y[o-290:o-290+289] for o in [861,1150,1439]])
    mm=score(yy,np.concatenate([preds[f'prediction_{o}'] for o in [861,1150,1439]]))
    ba=score(yy,np.concatenate([sources[f'balanced_native_{o}'] for o in [861,1150,1439]]))
    mu=score(yy,np.concatenate([sources[f'multifamily_{o}'] for o in [861,1150,1439]]))
    diagnostic['pooled']={'metrics':mm.tolist(),'gain_balanced_native_pct':(100*(1-mm/ba)).tolist(),'gain_multifamily_pct':(100*(1-mm/mu)).tolist(),
                          'balanced_native_metrics':ba.tolist(),'multifamily_metrics':mu.tolist()}
    report={'metric_order':['MAE','RMSE','MAPE','Masked_MAPE_1e4','Masked_MAPE_1e5'],'historical':diagnostic,
            'weights':w.tolist(),'diagnostic_only_no_weight_refit':True,'independent_blind_validation':False,'official_score_estimate':None,
            'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__}
    (P/'historical_results.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(P/'predictions.npz',**preds)
    np.savez_compressed(P/'formal_sources.npz',**{k:v for k,v in sources.items() if k.endswith('_1728')})
    export=P/'exports';export.mkdir(exist_ok=True)
    rows=[cols,*[[times[i],*r.tolist()] for i,r in enumerate(preds['prediction_1728'])]]
    (export/'payload.json').write_text(json.dumps({'filename':'grid273_CELL30_AGGRESSIVE_WEIGHTS_TRANSFER_1728_20261117.csv','rows':rows},separators=(',',':')),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
