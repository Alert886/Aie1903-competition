"""Reload model artifacts; verify prefix isolation and every candidate score."""
from round31_new_routes import *
from round27_verify import same_result
from round31_state import predict as state_predict
import copy,platform,scipy

def analog_replay(d,o,cfg,model):
    raw=d.values[:o];lookback=cfg['lookback'];origins=np.array(model['origins']);p=np.empty((289,30))
    for cell,rec in enumerate(model['selections']):
        indices=np.array(rec['indices']);w=np.array(rec['weights']);np.testing.assert_allclose(w.sum(),1)
        assert w.min()>=0 and len(indices)<=cfg['neighbors']
        loc=np.log1p(raw[-lookback:,cell]).mean();candidates=[];groups=set()
        for idx in indices:
            start=int(origins[idx//30]);c=int(idx%30);assert start>=lookback and start+288<o
            key=(start//288,c);assert key not in groups;groups.add(key)
            oldloc=np.log1p(raw[start-lookback:start,c]).mean()
            candidates.append(np.expm1(np.clip(np.log1p(raw[start:start+289,c])-oldloc+loc,0,23)))
        candidates=np.array(candidates)
        if cfg['loss']=='mean':p[:,cell]=w@candidates
        else:
            for h in range(289):p[h,cell]=weighted_median(candidates[:,h],w)
    return p

def main():
    d=Data();aa=load();raw_count=0;pred_count=0;row_count=0
    for branch in ['periodic','analog','rank','state']:
        screen=read(OUT/branch/'screen.json');assert screen['complete'];cache={}
        for cfg in screen['rows']:
            folder=OUT/branch/cfg['name'];ps={}
            for o in ALL:
                key=(cfg['name'],o)
                if key not in cache:
                    model=read(folder/f'model_{o}.json');assert model.get('last_label',o-1)<o
                    if branch=='periodic':
                        x=harmonic_design(np.arange(o,o+289),o,cfg['harmonics'])
                        raw=np.maximum(0,(x@np.array(model['coefficients']))*np.array(model['scale']))
                    elif branch=='analog':raw=analog_replay(d,o,cfg,model)
                    elif branch=='rank':
                        if model.get('fallback'):raw=aa[o]['b'].copy()
                        else:
                            b=aa[o]['b'];bins=np.digitize(b,np.array(model['knots'])[1:]);deltas=np.array(model['deltas'])
                            correction=deltas[np.arange(30)[None,:],bins];correction=np.clip(correction,-.5*np.maximum(b,1),.5*np.maximum(b,1));raw=np.maximum(0,b+correction)
                    else:
                        correction=cfg['amount']*np.array(model['innovation'])[None,:]*np.array(model['phi'])[None,:]**np.arange(1,290)[:,None]
                        raw=np.maximum(0,aa[o]['b']+correction)
                    if branch!='state':np.testing.assert_allclose(raw,np.load(folder/f'raw_{o}.npy'),rtol=1e-12,atol=1e-7)
                    cache[key]=raw;raw_count+=1
                raw=cache[key]
                replay=raw if branch=='state' else aa[o]['b']+cfg['amount']*(raw-aa[o]['b'])
                stored=np.load(OUT/cfg['folder']/f'prediction_{o}.npy');np.testing.assert_allclose(stored,replay,rtol=1e-12,atol=1e-7)
                assert stored.shape==(289,30) and np.isfinite(stored).all() and stored.min()>=0;pred_count+=1;ps[o]=stored
            same_result(assess(d,aa,ps),cfg['report']);row_count+=1
    # Each family re-evaluated after all values at/after forecast start are altered.
    o=1008;changed=copy.deepcopy(d);changed.values[o:]=1e12
    configs={b:read(OUT/b/'protocol.json')['configs'][0] for b in ['periodic','analog','rank','state']}
    for b in ['periodic','analog']:
        method=periodic if b=='periodic' else analog
        p,model=method(d,o,configs[b]);q,other=method(changed,o,configs[b]);np.testing.assert_array_equal(p,q);same_result(model,other)
    p,model=rank_correct(d,aa,o,configs['rank']);q,other=rank_correct(changed,aa,o,configs['rank']);np.testing.assert_array_equal(p,q);same_result(model,other)
    p,model=state_predict(d,o,aa[o]['b'],configs['state']);q,other=state_predict(changed,o,aa[o]['b'],configs['state']);np.testing.assert_array_equal(p,q);same_result(model,other)
    # The point metric helper used for selection agrees with established evaluation.
    rng=np.random.default_rng(42);y=rng.lognormal(14,1,(289,30));p=rng.lognormal(14,1,(289,30));ref=metrics(y,p)
    np.testing.assert_allclose(two(y,p),[ref[k] for k in KEYS[:2]],rtol=1e-12)
    assert row_count==90 and pred_count==630
    comp=read(OUT/'comparison.json');assert len(comp['rows'])==row_count
    for row in comp['rows']:
        r=row['report'];expected=all(v>=5 for v in r['gains'].values()) and all(v>=5 for v in r['raw_gains'].values()) and r['fold_wins']>=4
        assert r['reaches_target']==expected
    assert read(OUT/'diagnostic.json')['oracle_predictions_exported'] is False
    write(OUT/'verification.json',dict(candidates_checked=row_count,predictions_replayed=pred_count,raw_models_replayed=raw_count,
        raw_prefix_mutation_invariance_all_four_families=True,all_neighbor_trajectory_labels_before_origin=True,
        neighbor_day_cell_uniqueness_checked=True,horizon289_checked=True,dual_metrics_match=True,
        target_requires_two_individual_five_percent_gains=True,oracle_diagnostics_not_promoted=True,automatic_submission=False,
        source=sha(__file__),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))
    print('VERIFIED31',row_count,pred_count,raw_count,flush=True)

if __name__=='__main__':main()
