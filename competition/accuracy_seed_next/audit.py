"""Independent direct-current selection and overlap diagnostics, after joint freeze."""
from pathlib import Path
import time
import core as c
import numpy as np
import pandas as pd
ROOT=c.ROOT;PARENT=c.PARENT

def load(path):
    p=np.load(path,allow_pickle=False)
    assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
    return p

def reference_report(ps,paths):
    data=c.Data();ratios=[]
    for o in c.ALL:
        actual=c.metrics(data.values[o:o+289],ps[o]);ref=c.metrics(data.values[o:o+289],load(paths[o]))
        ratios.append([actual[k]/ref[k] for k in c.METRICS])
    r=np.array(ratios)
    return {'mean_gain_percent':float(100*(1-r.mean())),
            'metric_gain_percent':dict(zip(c.METRICS,(100*(1-r.mean(0))).tolist())),
            'improved_origins':int((r.mean(1)<1).sum()),'mean_metric_wins':int((r.mean(0)<1).sum()),
            'worst_single_deterioration_percent':float(max(0,100*(r.max()-1))),'ratios':r.tolist()}

def diagnostics(ps):
    data=c.Data();counts=np.zeros(len(data.values))
    for o in c.ALL:counts[o:o+289]+=1
    y=np.stack([data.values[o:o+289] for o in c.ALL]);p=np.stack([ps[o] for o in c.ALL]);base=np.stack([c.current(o) for o in c.ALL])
    w=np.stack([1/counts[o:o+289] for o in c.ALL])[...,None]*np.ones((1,1,217))
    def weighted(pred):
        ae=abs(pred-y);pe=100*ae/y
        out=[float(np.sum(w*ae)/w.sum()),float(np.sqrt(np.sum(w*ae**2)/w.sum())),float(np.sum(w*pe)/w.sum())]
        for threshold in [3e5,1e6]:
            mask=y>=threshold;out.append(float(np.sum(w[mask]*pe[mask])/w[mask].sum()))
        return np.array(out)
    ratio=weighted(p)/weighted(base)
    cell=abs(p-y).mean((0,1))/abs(base-y).mean((0,1));segments=[];bias=[]
    for a,b in [(0,96),(96,192),(192,289)]:
        r=[]
        for i in range(6):
            m=c.metrics(y[i,a:b],p[i,a:b]);ref=c.metrics(y[i,a:b],base[i,a:b]);r.append([m[k]/ref[k] for k in c.METRICS])
        segments.append({'start':a,'end_exclusive':b,'mean_gain_percent':float(100*(1-np.mean(r)))})
    for label,mask in [('low',y<3e5),('middle',(y>=3e5)&(y<1e6)),('high',y>=1e6)]:
        bias.append({'band':label,'candidate_relative_bias_percent':float(100*np.sum(p[mask]-y[mask])/y[mask].sum()),
                     'current_relative_bias_percent':float(100*np.sum(base[mask]-y[mask])/y[mask].sum())})
    return {'overlap_weighted_mean_gain_percent':float(100*(1-ratio.mean())),
            'overlap_weighted_metric_gain_percent':dict(zip(c.METRICS,(100*(1-ratio)).tolist())),
            'unique_timestamps':int((counts>0).sum()),'naive_timestamp_count':6*289,
            'overlap_definition':'Each observation timestamp has total weight1 across forecasts. Different lead forecasts remain distinct. Diagnostic, not selection or an independent test.',
            'cell_MAE_wins':int((cell<1).sum()),'cell_MAE_gain_quantiles_percent':dict(zip(['p10','p50','p90'],np.quantile(100*(1-cell),[.1,.5,.9]).tolist())),
            'horizon_segments':segments,'true_load_bias_diagnostic':bias}

def collect():
    assert (ROOT/'runs/joint_frozen.json').exists()
    items=[]
    def add(family,frozen_path,folder_function,seed='mean'):
        f=c.read(frozen_path)
        for i,recipe in enumerate(f['selected']):
            folder=folder_function(recipe);paths={o:folder/f'{o}.npy' for o in c.ALL+[1728]};ps={o:load(p) for o,p in paths.items()}
            name=family+'_'+recipe['name'];item={'name':name,'family':family,'recipe_index':i,'seed':seed,
                'frozen_path':frozen_path.relative_to(PARENT).as_posix(),'frozen_sha256':c.sha(frozen_path),
                'predictions':{str(o):{'path':p.relative_to(PARENT).as_posix(),'sha256':c.sha(p)} for o,p in paths.items()},
                'all_six':c.report(ps,c.ALL),'confirmation_only':c.report(ps,c.CONF),'diagnostics':diagnostics(ps)}
            csv=folder/'candidate.csv';frame=pd.read_csv(csv);data=c.Data()
            assert list(frame.columns)==['timestamp']+data.columns and frame.shape==(289,218)
            assert np.array_equal(pd.to_datetime(frame.timestamp).to_numpy(),data.timestamps[1728:].to_numpy())
            np.testing.assert_allclose(frame.iloc[:,1:].to_numpy(),ps[1728],rtol=1e-14,atol=1e-8)
            item['csv']={'path':csv.relative_to(PARENT).as_posix(),'sha256':c.sha(csv)};items.append(item)
    add('seed',ROOT/'runs/frozen.json',lambda r:ROOT/f"runs/final/{r['name']}/mean")
    add('fusion',PARENT/'fusion_regime_next/runs/frozen.json',lambda r:PARENT/f"fusion_regime_next/runs/final/{r['name']}")
    add('joint',ROOT/'runs/joint_frozen.json',lambda r:ROOT/f"runs/joint_final/{r['name']}")
    return items

def main():
    assert not (ROOT/'audit_packet.json').exists(),'Completed audit is immutable; use a new run for changes'
    items=collect();pool=[i for i in items if i['all_six']['preferred_five']]
    tier='five'
    if not pool:pool=[i for i in items if i['all_six']['fallback_four']];tier='four_fallback'
    chosen=max(pool,key=lambda i:i['all_six']['mean_gain_percent']) if pool else None
    summary={'created_unix':time.time(),'reference':c.BASE,'data':c.Data().fingerprint,'source_sha256':c.sha(__file__),
        'joint_protocol_sha256':c.sha(ROOT/'joint_protocol.json'),'candidates':items,'selected':chosen['name'] if chosen else None,
        'selection_tier':tier if chosen else 'retain_current','selection_rule':'Frozen joint_protocol retention rule, no confirmation-driven refitting.',
        'competition_submitted':False,'old_defaults_modified':False,'historical_not_blind':True}
    if chosen:
        ps={o:load(PARENT/chosen['predictions'][str(o)]['path']) for o in c.ALL}
        initial=PARENT/'lstm_scratch/runs/main/reference';manifest=c.read(initial/'manifest.json')
        paths={o:initial/f'fusion_{o}.npy' for o in c.ALL}
        for p in paths.values():assert c.sha(p)==manifest['files'][p.name]
        summary['selected_vs_initial_aligned']=reference_report(ps,paths)
        summary['initial_identity']=manifest['identity'];summary['initial_recipe']=manifest['recipe']
    pure=[];pf=c.read(PARENT/'lstm_shapelevel_next/runs/frozen.json')
    oldpure={o:PARENT/f'lstm_accuracy_next/runs/final/ensemble/equal_average/{o}.npy' for o in c.ALL}
    for recipe in pf['selected']:
        for seed in ['42','1903','2026','equal_average']:
            paths={o:PARENT/f"lstm_shapelevel_next/runs/final/{recipe['id']}/{seed}/{o}.npy" for o in c.ALL}
            ps={o:load(path) for o,path in paths.items()}
            pure.append({'id':recipe['id'],'name':recipe['name'],'seed':seed,
                         'vs_old_pure':reference_report(ps,oldpure),'vs_current_fusion':c.report(ps,c.ALL),
                         'prediction_sha256':{str(o):c.sha(path) for o,path in paths.items()}})
    summary['pure_results']=pure
    c.write(ROOT/'audit_packet.json',summary)
    rows=[{'candidate':i['name'],**{k:i['all_six'][k] for k in ['mean_gain_percent','mean_metric_wins','improved_origins','worst_single_deterioration_percent']},**i['all_six']['metric_gain_percent']} for i in items]
    frame=pd.DataFrame(rows);frame.to_csv(ROOT/'comparison.csv',index=False);print(frame.round(6).to_string(index=False));print('SELECTED',summary['selected'])

if __name__=='__main__':main()
