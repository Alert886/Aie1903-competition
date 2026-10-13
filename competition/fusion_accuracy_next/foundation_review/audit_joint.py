"""Independent saved-array metric/recipe audit; never trains or changes any candidate."""
from pathlib import Path
import sys, json, time, os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
HOME=ROOT.parent.parent
JOINT=HOME/'accuracy_joint_next'
sys.path.insert(0,str(HOME/'fusion_mean_next'))
import mean_run as refs
b=refs.b

def array_path(name,origin):
    group='development' if origin in b.DEV else 'final' if origin==1728 else 'confirmation'
    return JOINT/f'runs/{group}/{name}/{origin}.npy'

def summarize(rows,origins,reference):
    selected=[r for r in rows if r['origin'] in origins]
    ratios=np.array([r[reference]['ratios'] for r in selected])
    means=np.mean(ratios,axis=0);foldmeans=np.mean(ratios,axis=1)
    return dict(origins=origins,mean_gain_percent=float(100*(1-means.mean())),
        metric_gain_percent=dict(zip(b.METRICS,(100*(1-means)).tolist())),
        improved_metric_means=int(np.sum(means<1)),improved_fold_means=int(np.sum(foldmeans<1)),
        worst_single_metric_deterioration_percent=float(max(0,100*(ratios.max()-1))),
        worst_fold_mean_gain_percent=float(100*(1-foldmeans.max())),
        fold_mean_gain_percent={str(r['origin']):float(100*(1-ratios[i].mean())) for i,r in enumerate(selected)})

def rebuild(recipe,origin,binding,base):
    hats=b.hats(base);groups=recipe['groups']
    if groups==5:gates=hats
    elif groups==3:gates=np.broadcast_to(np.eye(3)[np.minimum(np.arange(289)//96,2)][:,None,:],(*base.shape,3))
    else:gates=np.ones((*base.shape,1))
    cols=[];names=[];inputs={}
    for member in binding['candidates']:
        if recipe['family']!='both' and member['family']!=recipe['family']:continue
        info=member['predictions'][str(origin)];path=HOME/info['path']
        assert b.sha(path)==info['sha256'];inputs[info['path']]=info['sha256']
        prediction=np.load(path,allow_pickle=False)
        d=np.expm1(np.log1p(base)+np.clip(np.log1p(prediction)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
        for k in range(groups):cols.append(d*gates[...,k]);names.append(f"{member['name']}_g{k}")
    for k in range(5):cols.append(base*hats[...,k]);names.append(f'calibration{k}')
    assert names==recipe['feature_names']
    return np.maximum(base+np.stack(cols,-1)@np.asarray(recipe['coefficients']),0),inputs

def main():
    result=b.read(JOINT/'runs/confirmation.json');frozen=b.read(JOINT/'runs/frozen.json')
    protocol=b.read(JOINT/'protocol.json');binding=b.read(JOINT/'confirmation_binding.json')
    checks={
        'confirmation_source':result['source_sha256']==b.sha(JOINT/'confirm.py'),
        'frozen_source':frozen['source_sha256']==b.sha(JOINT/'joint.py'),
        'frozen_protocol':frozen['protocol_sha256']==b.sha(JOINT/'protocol.json'),
        'frozen_binding':frozen['dev_binding_sha256']==b.sha(JOINT/'dev_binding.json'),
        'confirmation_frozen':result['frozen_sha256']==b.sha(JOINT/'runs/frozen.json'),
        'confirmation_binding':result['binding_sha256']==b.sha(JOINT/'confirmation_binding.json'),
        'binding_frozen':binding['frozen_sha256']==b.sha(JOINT/'runs/frozen.json')}
    assert all(checks.values()),checks
    data=b.Data();audited=[];hashes={};max_metric_delta=0.
    for recipe in frozen['selected']:
        name=recipe['name'];reported=next(r for r in result['results'] if r['name']==name);folds=[];reconstruction=[]
        for origin in b.ALL+[1728]:
            path=array_path(name,origin);pred=np.load(path,allow_pickle=False)
            assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all();hashes[str(path.relative_to(HOME))]=b.sha(path)
            references={}
            for ref in ['current','strong']:
                rp=refs.paths(origin)[ref];assert b.sha(rp)==protocol['reference_sha256'][str(origin)][ref]
                references[ref]=np.load(rp,allow_pickle=False);hashes[str(rp.relative_to(HOME))]=b.sha(rp)
            rebuilt,inputs=rebuild(recipe,origin,binding,references['current']);hashes.update(inputs)
            np.testing.assert_allclose(rebuilt,pred,rtol=1e-13,atol=1e-8)
            reconstruction.append({'origin':origin,'maximum_absolute_difference':float(np.abs(rebuilt-pred).max())})
            if origin==1728:final=pred;continue
            y=data.values[origin:origin+289]
            metrics=b.metrics(y,pred)
            saved=next(r for r in reported['all_six']['folds'] if r['origin']==origin)
            for key in b.METRICS:
                max_metric_delta=max(max_metric_delta,abs(metrics[key]-saved['metrics'][key]))
                assert metrics[key]==saved['metrics'][key]
            row={'origin':origin,'metrics':metrics}
            for ref,values in references.items():
                rm=b.metrics(y,values)
                ratio=[metrics[k]/rm[k] for k in b.METRICS]
                np.testing.assert_array_equal(ratio,saved[ref]['ratios'])
                row[ref]={'metrics':rm,'ratios':ratio,'improved_metrics':int(np.sum(np.array(ratio)<1))}
            folds.append(row)
        stages={stage:{ref:summarize(folds,origins,ref) for ref in ['current','strong']} for stage,origins in [('development',b.DEV),('confirmation',b.CONFIRM),('all_six',b.ALL)]}
        for stage,record in [('all_six',reported['all_six']),('confirmation',reported['confirmation_only'])]:
            for ref in ['current','strong']:
                np.testing.assert_allclose(stages[stage][ref]['mean_gain_percent'],record[ref]['mean_gain_percent'],rtol=0,atol=1e-12)
                np.testing.assert_allclose(list(stages[stage][ref]['metric_gain_percent'].values()),list(record[ref]['metric_gain_percent'].values()),rtol=0,atol=1e-12)
        csv=JOINT/f'runs/final/{name}/candidate.csv';assert b.sha(csv)==reported['csv_sha256']
        frame=pd.read_csv(csv,parse_dates=['timestamp'])
        assert frame.shape==(289,218) and frame.columns.tolist()==['timestamp',*data.columns]
        assert pd.DatetimeIndex(frame.timestamp).equals(data.timestamps[1728:])
        values=frame[data.columns].to_numpy();assert values.shape==(289,217) and np.isfinite(values).all() and (values>=0).all()
        np.testing.assert_allclose(values,final,rtol=1e-14,atol=1e-8)
        csv_record={'path':str(csv.relative_to(HOME)),'sha256':b.sha(csv),'forecast_shape':[289,217],'file_shape':[289,218],
                    'timestamps_and_column_order_valid':True,'finite_nonnegative':True,'maximum_roundtrip_difference':float(np.abs(values-final).max())}
        audited.append({'name':name,'stages':stages,'folds':folds,'csv':csv_record,'recipe_reconstruction':reconstruction})
    target=next(r for r in audited if r['name']=='pure_g3_p0.1')['stages']['all_six']['current']
    assert target['improved_metric_means']==4 and target['improved_fold_means']==6
    assert target['metric_gain_percent']['M3']<0
    report={'scope':'Independent saved npy + canonical metrics; direct recipe reconstruction from bound predictions; no training, refitting, reselection or submission.',
        'created_unix':time.time(),'checks':checks,'metric_matches_report_exactly':True,'maximum_metric_difference':max_metric_delta,
        'data_fingerprint':data.fingerprint,'metric_source_sha256':b.sha(HOME/'lstm_scratch/lstm_lab/core.py'),
        'audited_sources':{str(p.relative_to(HOME)):b.sha(p) for p in [JOINT/'joint.py',JOINT/'confirm.py',JOINT/'protocol.json',JOINT/'runs/frozen.json',JOINT/'runs/confirmation.json',Path(__file__)]},
        'input_sha256':hashes,'results':audited,'historical_overlapping_not_blind':True}
    b.write(ROOT/'joint_audit.json',report)
    for row in audited:print(row['name'],row['stages']['all_six']['current'],flush=True)
    print('AUDIT_PASSED',ROOT/'joint_audit.json',flush=True)

if __name__=='__main__':main()
