"""Verify saved severity distributions, actual Round11 guards, and causal state features."""
import round32_bursts as core
import round32_dense as dense
from round32_bursts import *
from round27_verify import same_result
import copy,platform

def reload_models(folder):
    return {p.stem:lgb.Booster(model_str=p.read_text(encoding='utf-8')) for p in folder.glob('*.txt')}

def main():
    d=Data();baseline=load();replayed=0;models_checked=0;components_checked=0;class_rows_checked=0;cache={}
    for branch,module in [('',core),('dense',dense)]:
        folder=OUT/branch;aa,packs=module.prepare(d);screen=read(folder/'screen.json');assert screen['complete']
        proto=read(folder/'protocol.json');cfgs={c['name']:c for c in proto['configs']};parts={};inners={};records={}
        for name,cfg in cfgs.items():
            for o in ALL:
                path=folder/'models'/name/str(o);full=reload_models(path/'full');inner=reload_models(path/'inner')
                info=read(path/'full/fit.json');ii=read(path/'inner/fit.json');models_checked+=len(full)+len(inner)
                rec=read(folder/'records'/name/f'{o}.json');assert rec['last_label']<o and rec['validation_reference']=='Round11'
                assert ii['last_label']<rec['cut'] and info['last_label']<o
                v=validation_pack(d,baseline,aa,o,rec['cut']);records[name,o]=rec
                assert (v is not None)==rec['validation_available']
                for step in proto['steps']:
                    key=(name,o,step);recalc=module.components(aa[o],full,info,step)
                    with np.load(folder/f'components/{name}/{o}_s{step}.npz') as f:part={k:f[k] for k in f.files}
                    assert part.keys()==recalc.keys()
                    for k in part:np.testing.assert_allclose(part[k],recalc[k],rtol=1e-12,atol=1e-7)
                    assert (part['normal_q']>=0).all() and (part['normal_q']<=part['threshold'][None]+1e-7).all()
                    assert (part['burst_q']>=part['threshold'][None]-1e-7).all()
                    for state in ['normal','burst']:assert (np.diff(part[state+'_q'],axis=0)>=-1e-7).all()
                    parts[key]=part;components_checked+=1
                    inners[key]=(v,None if v is None else module.components(v,inner,ii,step))
        for row in screen['rows']:
            ps={}
            for o in ALL:
                key=(row['config'],o,row['step']);a=parts[key];v,iv=inners[key];b=baseline[o]['b']
                full=action(a,'full',row['kind']);static=action(a,'static',row['kind'])
                p=(1-row['amount'])*b+row['amount']*full if row['route']=='replace' else np.maximum(0,b+row['amount']*np.clip(full-static,-.5*b,.5*b))
                decision=next(r for r in records[row['config'],o]['decisions'] if all(r[k]==row[k] for k in ['step','kind','route','amount']))
                good=False
                if v is not None:
                    vb=v['reference'];vf=action(iv,'full',row['kind']);vs=action(iv,'static',row['kind'])
                    vp=(1-row['amount'])*vb+row['amount']*vf if row['route']=='replace' else np.maximum(0,vb+row['amount']*np.clip(vf-vs,-.5*vb,.5*vb))
                    ratios=two(v['y'],vp,weights(v['t']))/two(v['y'],vb,weights(v['t']))
                    np.testing.assert_allclose(ratios,decision['ratios'],rtol=1e-12);good=bool((ratios<1).all())
                else:assert decision['ratios'] is None
                assert good==decision['accepted']
                if row['guard']=='guarded' and not good:p=b.copy()
                stored=np.load(folder/'runs'/row['name']/f'prediction_{o}.npy')
                np.testing.assert_allclose(stored,p,rtol=1e-12,atol=1e-7)
                assert stored.shape==(289,30) and np.isfinite(stored).all() and stored.min()>=0;ps[o]=stored;replayed+=1
            same_result(assess(d,baseline,ps),row['report'])
        bounds={'0-1h':(0,12),'1-6h':(12,72),'6-24h':(72,289),'all':(0,289)}
        for record in read(folder/'classification.json'):
            a=parts[record['config'],record['origin'],record['step']];lo,hi=bounds[record['band']]
            y=d.values[record['origin']:record['origin']+289]
            q=quality(y[lo:hi],a['prob_'+record['mode']][lo:hi],a['threshold'][lo:hi],float(a['prior']))
            same_result(q,{k:record[k] for k in q});class_rows_checked+=1
        if branch=='dense':cache=dict(parts=parts,inners=inners,aa=aa,packs=packs)
    # Lead-limited correction is exactly zero outside its registered range.
    for row in read(OUT/'horizon/screen.json')['rows']:
        ps={m:{} for m in ['direct','guarded']}
        for rec in row['records']:
            o=rec['origin'];a=cache['parts']['leaves7',o,128];v,iv=cache['inners']['leaves7',o,128];b=baseline[o]['b']
            delta=row['amount']*np.clip(action(a,'full',row['kind'])-action(a,'static',row['kind']),-.5*b,.5*b);delta[row['horizon']:]=0
            good=False
            if v is not None:
                vb=v['reference'];dv=row['amount']*np.clip(action(iv,'full',row['kind'])-action(iv,'static',row['kind']),-.5*vb,.5*vb)
                lead=np.rint(v['x'][:,0,13]*288).astype(int);dv[lead>=row['horizon']]=0
                ratios=two(v['y'],np.maximum(0,vb+dv),weights(v['t']))/two(v['y'],vb,weights(v['t']))
                np.testing.assert_allclose(ratios,rec['ratios'],rtol=1e-12);good=bool((ratios<1).all())
            assert good==rec['accepted']
            for mode in ps:
                p=np.maximum(0,b+delta) if mode=='direct' or good else b.copy()
                stored=np.load(OUT/'horizon/runs'/row['name']/mode/f'prediction_{o}.npy');np.testing.assert_allclose(stored,p,rtol=1e-12,atol=1e-7)
                np.testing.assert_array_equal(stored[row['horizon']:],b[row['horizon']:]);ps[mode][o]=stored;replayed+=1
        for mode in ps:same_result(assess(d,baseline,ps[mode]),row[mode])
    # Mutating future labels cannot change any current-window feature or training target.
    changed=copy.deepcopy(d);changed.values[1008:]=1e12
    for module in [core,dense]:
        aa,packs=module.prepare(d);bb,other=module.prepare(changed)
        for o in [576,720,864,1008]:
            for k in aa[o]:np.testing.assert_array_equal(aa[o][k],bb[o][k])
            for k in packs[o]:np.testing.assert_array_equal(packs[o][k],other[o][k])
        if module==dense:assert len(np.unique(packs[1008]['t']%12))==12
        else:assert len(np.unique(packs[1008]['t']%12))==1
    # Fresh refit of an actual near-horizon classifier checks deterministic training.
    pack=cache['packs'][576];mask=(pack['lead']<12);x=matrix(pack['x'][mask],'full')
    label=(pack['y'][mask]>pack['threshold'][mask]).ravel().astype(int);w=weights(pack['t'][mask]).ravel()
    model=train(x,label,w,dict(leaves=7),'binary');saved=lgb.Booster(model_str=(OUT/'dense/models/leaves7/576/full/prob_full_b0.txt').read_text(encoding='utf-8'))
    np.testing.assert_allclose(model.predict(x,num_threads=4),saved.predict(x,num_threads=4),rtol=1e-12,atol=1e-12)
    # Mixture median differs from averaging state medians; verify an exact two-point case.
    base=np.ones((1,1));a=dict(normal_q=np.ones((3,1,1))*100,burst_q=np.ones((3,1,1))*1000,
        normal_mean=base*100,burst_mean=base*1000,prob_full=base*.25,scales=np.array([1000.,300.]))
    np.testing.assert_allclose(action(a,'full','median'),100,atol=1e-6)
    np.testing.assert_allclose(action(a,'full','dual'),280,atol=1e-6)
    a['prob_full']=base*.75;np.testing.assert_allclose(action(a,'full','median'),1000,atol=1e-6)
    assert replayed==952 and models_checked==476 and components_checked==35 and class_rows_checked==240
    write(OUT/'verification.json',dict(predictions_replayed=replayed,model_files_reloaded=models_checked,component_arrays_replayed=components_checked,
        classification_rows_recomputed=class_rows_checked,future_prefix_and_training_isolation=True,actual_Round11_temporal_guards_checked=True,
        dense_sampling_all_12_phases=True,independent_classifier_refit_equal=True,mixture_median_and_dual_closed_form_checked=True,
        prediction_horizon289=True,automatic_submission=False,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,lightgbm=lgb.__version__,source=sha(__file__)))
    print('VERIFIED32',replayed,models_checked,components_checked,flush=True)

if __name__=='__main__':main()
