"""Independent numpy reconstruction and scoring for the already frozen gate trial."""
from pathlib import Path
import importlib.util,sys,json
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import gate as g
ROOT=g.ROOT;PROJECT=g.PROJECT
def independent_metrics(y,p):
    error=np.abs(p-y)
    return np.array([error.mean(),np.sqrt(np.square(error).mean()),100*(error/y).mean(),
        100*(error[y>=3e5]/y[y>=3e5]).mean(),100*(error[y>=1e6]/y[y>=1e6]).mean()])
def load_expert(expert,o):
    file=g.TOTO/'runs_v2/forecasts'/expert['config']/f'{o}.npy';meta=g.read(file.with_suffix('.json'))
    assert meta['protocol_sha256']==g.c.sha(g.TOTO/'protocol_v2.json')
    assert meta['sha256']==g.c.sha(file) and meta['prefix_mutation']
    raw=np.load(file,allow_pickle=False);idx=meta['quantiles'].index(expert['quantile'])
    assert raw.shape==(217,9,289)
    return raw[:,idx,:].T
def rebuild(row,o):
    base=np.load(g.c.BASE/f'{o}.npy',allow_pickle=False)
    co=np.array(row['coefficients']);p=base.copy()*(1+co[-1])
    if row.get('control',False):return p
    cfg=row['gate'];delta=[]
    for e in g.EXPERTS:
        change=load_expert(e,o)-base
        if cfg['threshold'] is not None:
            mask=change>0 if cfg['positive_only'] else np.ones(change.shape,dtype=bool)
            change=change.copy();factor=base/(base+cfg['threshold']);change[mask]*=factor[mask]
        delta.append(change)
    for w,d in zip(co[:-1],delta):p+=w*d
    return p
def calc_report(pred,origins,data):
    ratios=[]
    for o in origins:
        y=data.values[o:o+289];base=np.load(g.c.BASE/f'{o}.npy',allow_pickle=False)
        ratios.append(independent_metrics(y,pred[o])/independent_metrics(y,base))
    a=np.array(ratios)
    return dict(mean_gain_percent=float(100*(1-a.mean())),metric_gain_percent=dict(zip(g.c.METRICS,(100*(1-a.mean(0))).tolist())),
        metric_wins=int((a.mean(0)<1-1e-8).sum()),fold_wins=int((a.mean(1)<1-1e-8).sum()),
        worst_single_deterioration_percent=float(max(0,100*(a.max()-1))),ratios=a)
def compare_report(actual,record):
    for k in ['mean_gain_percent','worst_single_deterioration_percent']:assert abs(actual[k]-record[k])<1e-10,(k,actual[k],record[k])
    for k in ['metric_wins','fold_wins']:assert actual[k]==record[k]
    for k in g.c.METRICS:assert abs(actual['metric_gain_percent'][k]-record['metric_gain_percent'][k])<1e-10
    assert np.allclose(actual['ratios'],[x['ratios'] for x in record['folds']],rtol=0,atol=1e-12)
def main():
    frozen=g.frozen();confirm=g.read(ROOT/'runs/confirmation.json');binding=g.read(ROOT/'runs/confirmation_input_binding.json')
    fh=g.c.sha(ROOT/'runs/frozen.json');assert confirm['frozen_sha256']==binding['frozen_sha256']==fh
    for path,h in binding['input_sha256'].items():assert g.c.sha(PROJECT/path)==h,path
    data=g.c.Data();dev=g.read(ROOT/'runs/development.json');checks=[]
    for row in dev['candidates']+dev['controls']:
        pred={};worst=0.
        for o in g.c.DEV:
            p=rebuild(row,o);record=row['predictions'][str(o)];file=PROJECT/record['path']
            assert g.c.sha(file)==record['sha256'];saved=np.load(file,allow_pickle=False)
            worst=max(worst,float(abs(p-saved).max()));assert np.allclose(p,saved,rtol=1e-12,atol=1e-7)
            pred[o]=saved
        actual=calc_report(pred,g.c.DEV,data);compare_report(actual,row['report'])
        checks.append(dict(name=row['name'],max_rebuild_absolute=worst,metrics_exact_tolerance_pass=True))
    final=[]
    for row in confirm['candidates']:
        pred={};worst=0.
        for o in g.c.ALL+[1728]:
            file=PROJECT/row['predictions'][str(o)]['path'];assert g.c.sha(file)==row['predictions'][str(o)]['sha256']
            saved=np.load(file,allow_pickle=False);a=rebuild(row['recipe'],o);b=rebuild(row['recipe'],o)
            assert np.array_equal(a,b);worst=max(worst,float(abs(a-saved).max()))
            assert saved.shape==(289,217) and np.isfinite(saved).all() and (saved>=0).all()
            assert np.allclose(a,saved,rtol=1e-12,atol=1e-7);pred[o]=saved
        results={}
        for name,origins in [('development',g.c.DEV),('confirmation',g.c.CONF),('all',g.c.ALL)]:
            actual=calc_report(pred,origins,data);compare_report(actual,row[name]);actual.pop('ratios');results[name]=actual
        csv=PROJECT/row['csv']['path'];assert g.c.sha(csv)==row['csv']['sha256'];frame=pd.read_csv(csv)
        assert frame.shape==(289,217) and frame.columns.tolist()==data.columns
        assert np.isfinite(frame.to_numpy()).all() and (frame.to_numpy()>=0).all()
        csv_error=float(abs(frame.to_numpy()-pred[1728]).max());assert np.allclose(frame.to_numpy(),pred[1728],rtol=6e-10,atol=1e-5)
        final.append(dict(name=row['name'],metrics=results,max_rebuild_absolute=worst,
            repeated_weight_reload_exact=True,CSV=dict(sha256=g.c.sha(csv),shape=[289,217],max_roundtrip_absolute=csv_error)))
    # Re-evaluate only preprocessing causality, not models; CPU and no refitting.
    spec=importlib.util.spec_from_file_location('gate_toto_preprocessing',g.TOTO/'run_v2.py')
    toto=importlib.util.module_from_spec(spec);spec.loader.exec_module(toto);prefix=[]
    for o in g.c.ALL+[1728]:
        altered=data.values.copy();altered[o:]=1e12
        for cfg in [dict(context=576,transform='raw',group='joint'),dict(context=576,transform='raw',group='uni')]:
            a=toto.inputs(data.values,o,cfg);b=toto.inputs(altered,o,cfg)
            assert all(np.array_equal(x,y) for x,y in zip(a,b))
        prefix.append(dict(origin=o,input_end=o-1,output_end=o+288,
            output_first_timestamp=str(data.timestamps[o]),output_last_timestamp=str(data.timestamps[o+288]),
            Toto_preprocessing_future_mutation_exact=True,gate_reads_only_predictions=True))
    report=dict(passed=True,protocol_sha256=g.c.sha(ROOT/'protocol.json'),frozen_sha256=fh,
        confirmation_sha256=g.c.sha(ROOT/'runs/confirmation.json'),input_binding_sha256=g.c.sha(ROOT/'runs/confirmation_input_binding.json'),
        development_checks=checks,candidates=final,prefix_and_mapping=prefix,model_training_or_GPU_used=False,
        limitations='Only fixed caches/coefficients reloaded. Pretrained neural forward pass not rerun. Baseline/expert causal provenance inherited and hash checked. This follows prior CONF failure; not independent blind validation.')
    g.write(ROOT/'runs/independent_audit.json',report);print('INDEPENDENT_AUDIT_PASS',len(checks),len(final),flush=True)
if __name__=='__main__':main()
