"""Replay CPU model artifacts, temporal decisions, and dual-only score tables."""
from round30_cpu import *
from round27_verify import same_result
import copy

def main():
    d=Data();aa=load();count=0;treecache={}
    for branch in ['convex','trees']:
        screen=read(OUT/branch/'screen.json');assert screen['complete'];expected=6 if branch=='convex' else 24;assert len(screen['rows'])==expected
        for row in screen['rows']:
            folder=OUT/branch/row['name'];preds={m:{} for m in ['direct','guarded']}
            if branch=='trees':folder=folder/f's{row["step"]}_a{row["amount"]}'
            for rec in row['records']:
                o=rec['origin'];a=aa[o];p=a['b'].copy();pg=p.copy()
                if not rec.get('fallback'):
                    assert rec['last_label']<o and rec['cut']<o
                    pack=mature(d,aa,o);valid=pack['t']>=rec['cut'];w=weights(pack['t'][valid])
                    if branch=='convex':
                        c=np.array(rec['model']['coefficients']);groups=1 if row['mode']=='global' else 3
                        assert c.min()>=0 and np.all(c.reshape(groups,-1).sum(1)>=.75-1e-7) and np.all(c.reshape(groups,-1).sum(1)<=1.25+1e-7)
                        p=convex_predict(a,rec['model'],row)
                        v={k:pack[k][valid] for k in ['b','p']};pv=convex_predict(v,rec['inner'],row)
                        ratio=two(pack['y'][valid],pv,w)/two(pack['y'][valid],v['b'],w)
                        np.testing.assert_allclose(ratio,rec['validation_ratios'],rtol=1e-12)
                        good=bool((ratio<1).all());assert good==rec['guard_accepted']
                    else:
                        key=(row['name'],o)
                        if key not in treecache:
                            parent=OUT/branch/row['name']
                            treecache[key]=[lgb.Booster(model_str=(parent/f'{stem}_{o}.txt').read_text(encoding='utf-8')) for stem in ['model','inner']]
                        model,inner=treecache[key];p=tree_predict(a,model,row['step'],row['amount'])
                        v={k:pack[k][valid] for k in ['b','x']};pv=tree_predict(v,inner,row['step'],row['amount'])
                        ratio=two(pack['y'][valid],pv,w)/two(pack['y'][valid],v['b'],w)
                        decision=next(q for q in rec['decisions'] if q['step']==row['step'] and q['amount']==row['amount'])
                        np.testing.assert_allclose(ratio,decision['ratios'],rtol=1e-12);good=bool((ratio<1).all());assert good==decision['accepted']
                    if good:pg=p.copy()
                for mode,replay in [('direct',p),('guarded',pg)]:
                    stored=np.load(folder/mode/f'prediction_{o}.npy');np.testing.assert_allclose(stored,replay,rtol=1e-12,atol=1e-7)
                    assert stored.shape==(289,30) and np.isfinite(stored).all() and stored.min()>=0
                    preds[mode][o]=stored;count+=1
            for mode in preds:same_result(assess(d,aa,preds[mode]),row[mode])
    # Actual score helper against the project's five-metric implementation, using only its first two.
    y=np.arange(1,31.).reshape(10,3)*1e5;p=y*np.linspace(.8,1.2,30).reshape(10,3)
    mm=metrics(y,p);np.testing.assert_allclose(two(y,p),[mm[k] for k in KEYS[:2]],rtol=1e-12)
    altered=copy.deepcopy(d);altered.values[1008:]=1e12
    pack=mature(d,aa,1008);other=mature(altered,aa,1008)
    for k in pack:np.testing.assert_array_equal(pack[k],other[k])
    take=np.ones(len(pack['t']),bool);cfg=dict(mode='global',reg=.001)
    same_result(convex_fit(pack,take,cfg),convex_fit(other,take,cfg))
    # Fixed quantile decisions and smoothing are recomputed by the production functions.
    from round30_decisions import SOURCES,decision
    from scipy.ndimage import uniform_filter1d,median_filter
    scales=read(OUT/'decisions/protocol.json')['scales'];qcache={};extra=0
    for row in read(OUT/'decisions/screen.json')['rows']:
        ps={}
        for o,a in aa.items():
            if 'source' in row:
                key=(row['source'],row['mae_weight'],o)
                if key not in qcache:
                    q=np.maximum.accumulate(np.load(SOURCES[row['source']]/f'quantiles_{o}.npy'),axis=0)
                    qcache[key]=decision(q,np.array(scales[str(o)]),row['mae_weight'])
                replay=(1-row['amount'])*a['b']+row['amount']*qcache[key]
            else:
                b=a['b'];smooth=uniform_filter1d(b,row['width'],axis=0,mode='nearest') if row['kind']=='mean' else median_filter(b,size=(row['width'],1),mode='nearest')
                replay=b+row['amount']*(smooth-b)
            stored=np.load(OUT/'decisions'/row['name']/f'prediction_{o}.npy');np.testing.assert_allclose(stored,replay,rtol=1e-12,atol=1e-7)
            ps[o]=stored;extra+=1
        same_result(assess(d,aa,ps),row['report'])
    gpu=read(OUT/'gpu_verification.json');assert gpu['training_runs']==56 and gpu['fresh_model_checkpoints_replayed']==224
    assert len(list((OUT/'neural').glob('*/*/*/complete.json')))==56
    from round30_direct import feature,training
    rawscreen=read(OUT/'direct/screen.json');assert rawscreen['complete'] and len(rawscreen['rows'])==36
    fcache={o:feature(d,o) for o in ALL};rawmodels={};raw_count=0
    for r in rawscreen['rows']:
        ps={}
        for rec in r['records']:
            o=rec['origin'];assert rec['last_label']<o;key=(r['name'],o)
            if key not in rawmodels:rawmodels[key]=lgb.Booster(model_str=(OUT/'direct'/r['name']/f'model_{o}.txt').read_text(encoding='utf-8'))
            q=tree_predict(fcache[o],rawmodels[key],r['step'],1.)
            replay=aa[o]['b']+r['amount']*(q-aa[o]['b']);stored=np.load(OUT/r['folder']/f'prediction_{o}.npy')
            np.testing.assert_allclose(stored,replay,rtol=1e-12,atol=1e-7);assert stored.shape==(289,30) and np.isfinite(stored).all() and stored.min()>=0
            ps[o]=stored;raw_count+=1
        same_result(assess(d,aa,ps),r['report'])
    for o in [576,720,864,1008]:
        f1=feature(d,o);f2=feature(altered,o)
        for k in f1:np.testing.assert_array_equal(f1[k],f2[k])
    p1=training(d,1008,{});p2=training(altered,1008,{})
    for k in p1:np.testing.assert_array_equal(p1[k],p2[k])
    ensemble_count=0
    for folder in (OUT/'neural').iterdir():
        for step in [100,200,400,800]:
            ensemble={o:np.mean([np.load(folder/f's{s}/{o}/prediction{step}.npy') for s in [42,1903]],axis=0) for o in ALL}
            for amount in [.1,.25,.5,.75,1.]:
                name=f'{folder.name}_2seeds_step{step}_mix{amount}'
                for o in ALL:
                    p=np.load(OUT/'neural_ensembles'/name/f'prediction_{o}.npy')
                    np.testing.assert_allclose(p,aa[o]['b']+amount*(ensemble[o]-aa[o]['b']),rtol=1e-12,atol=1e-7);ensemble_count+=1
    comparison=read(OUT/'comparison.json');assert comparison['complete']
    qualified=[r for r in comparison['rows'] if r['report']['reaches_target']]
    assert qualified==comparison['target_candidates']
    for r in comparison['rows']:
        gain=np.array(list(r['report']['gains'].values()));raw=np.array(list(r['report']['raw_gains'].values()))
        expected=bool((gain>=5).all() and (raw>=5).all() and r['report']['fold_wins']>=4)
        assert expected==r['report']['reaches_target']
    write(OUT/'verification.json',dict(cpu_predictions_replayed=count,quantile_and_smooth_predictions_replayed=extra,
        raw_tree_predictions_replayed=raw_count,raw_tree_models_reloaded=len(rawmodels),raw_tree_prefix_and_training_isolation=True,
        neural_ensemble_predictions_replayed=ensemble_count,
        tree_models_reloaded=len(treecache)*2,dual_metrics_checked=True,temporal_guard_decisions_replayed=True,
        future_label_isolation=True,gpu_checkpoints_independently_replayed=224,training_runs=56,
        acceptance_requires_both_metrics_5_percent=True,automatic_submission=False,
        scope='New methods conditional on frozen upstream inputs; history reused, not a hidden-test score',source=sha(__file__)))
    print('VERIFIED30',count,extra,len(treecache)*2,flush=True)

if __name__=='__main__':main()
