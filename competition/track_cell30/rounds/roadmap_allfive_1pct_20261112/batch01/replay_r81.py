"""Isolate R81 input slots using weekday-only new clock/empirical features.

Frozen legacy quantile/upstream outputs are inherited. This is deliberately not
called an exact historical replay of the Sunday-informed legacy head.
"""
import ast
import copy
import functools
import pandas as pd
from common import *
from preflight import functions

R48='round48_cell30_causal_state_20261104'
R60='round60_cell30_gpu_representations_20261104'
R61='round61_cell30_cell_scale_calibrated_gpu_pareto_20261104'
R64='round64_cell30_toto2_t0beta_families_20261104'
R65='round65_cell30_seven_family_grand_pareto_20261104'
R81='round81_cell30_eight_phase_harmonic_bayes_20261104'

@functools.lru_cache(maxsize=150)
def quantile(directory, model, transform, origin, expected):
    path=ROOT/directory/'gpu/foundation'/model/transform/str(origin)
    meta=read(path/'complete.json')
    assert meta['input_sha256']==expected and meta['max_observation']==origin-1
    q=np.load(path/'quantiles.npy',allow_pickle=False);l=np.array(meta['levels'])
    assert q.shape==(len(l),289,30) and np.isfinite(q).all()
    return q,l

def empirical_weekday(values, positions, original_origin):
    assert len(values)==len(positions) and len(values)>0
    order=np.argsort(values,axis=0,kind='stable');v=np.take_along_axis(values,order,axis=0)
    clocks=np.asarray(positions)[order]%288
    masks=[np.ones_like(v),1/np.maximum(v,1),np.where(v>=3e5,1/np.maximum(v,1),0),np.where(v>=1e6,1/np.maximum(v,1),0)]
    keys=['mae','mape','m300k','m1m'];out={k:[] for k in ['rmse',*keys]}
    for radius in (18,36):
        rows={k:[] for k in out}
        for h in range(288):
            d=abs(clocks-(original_origin+h)%288);d=np.minimum(d,288-d)
            w=np.maximum(1-d/(radius+1),0)+8/original_origin
            rows['rmse'].append((w*v).sum(0)/w.sum(0))
            for k,m,floor in zip(keys,masks,[0,1,3e5,1e6]):
                wm=w*m;t=wm.sum(0);i=(wm.cumsum(0)<.5*t).sum(0).clip(0,len(v)-1)
                rows[k].append(np.where(t>0,np.maximum(v[i,np.arange(30)],floor),floor))
        for k in out:out[k].append(np.stack(rows[k]+[rows[k][0]]))
    return {k:.5*(v[0]+v[1]) for k,v in out.items()}

def namespace():
    scripts=ROOT/'track_cell30/scripts'
    ns={'np':np,'pd':pd,'H':289,'CELLS':30}
    functions(scripts/'round41_fit.py',['at_quantile','integral'],ns)
    ns.update(load_toto_variant=lambda m,t,o,s:quantile(R64,m,t,o,s),
              load_t0beta=lambda t,o,s:quantile(R64,'t0beta',t,o,s),
              load_quantiles=lambda m,t,o,s:quantile(R48,m,t,o,s),
              load_gpu_variant=lambda m,t,o,s:quantile(R60,m,t,o,s))
    functions(scripts/'round81_cell30_eight_phase.py',['eight_phase_weights','build_14model_33q_bayes'],ns)
    tree=ast.parse((scripts/'round81_cell30_eight_phase.py').read_text(encoding='utf-8'))
    fn=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build_r81_for_origin'))
    # Drop only synthetic missing rows in clock summaries; none contain Sunday observations.
    class SafeClock(ast.NodeTransformer):
        def visit_Assign(self,node):
            if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='sub':
                return [node,*ast.parse('sub = sub[np.isfinite(sub).all(axis=1)]\nassert len(sub)>0').body]
            return node
    fn=SafeClock().visit(fn)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(scripts/'round81_cell30_eight_phase.py'),'exec'),ns)
    return ns

def main():
    out=HERE/'wiring_results.json'
    if out.exists():raise FileExistsError(out)
    assert (HERE/'HEAD_PLAN.json').exists()
    data=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert hashlib.sha256(data.read_bytes()).hexdigest()=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(data,index_col=0);times=pd.to_datetime(frame.index)
    assert not (times.dayofweek>=5).any() and frame.shape==(1438,30)
    ns=namespace();cases=truth_cases();correct={};substituted={};cached={};saved={}
    for o in ORIGINS:
        n=o-290;prefix=np.full((o,30),np.nan);prefix[290:]=frame.iloc[:n].to_numpy(float)
        timestamps=frame.index[n:n+289]
        assert len(timestamps)==289
        emp=empirical_weekday(prefix[290:],np.arange(290,o),o)
        expected=read(ROOT/R48/'plan.json')['origins']
        expected=next(x['sha256'] for x in expected if x['origin']==o)
        args=dict(y_prefix=prefix,o=o,sha_o=expected,timestamps=timestamps,
            r78=prediction('round78_cell30_diurnal_four_zone_20261104',o,'c30_diurnal_grand_pareto'),
            ref=prediction(R48,o,'R45_style_causal_rebuild'),r56=prediction('round56_cell30_fourier_regime_hybrid_20261104',o,'fourier_r54_bridge'),
            r60=prediction(R60,o,'gpu_gated_pareto'),r61=prediction(R61,o,'cal_gpu_pareto_25'),
            r64_br=prediction(R64,o,'toto2_r56_bridge'),r65_g61=prediction(R65,o,'grand_pareto_br_g61'),emp=emp)
        a=ns['build_r81_for_origin'](**args)
        b=ns['build_r81_for_origin'](**{**args,'r60':prediction(R65,o,'grand_pareto_br_g60'),'r61':prediction(R64,o,'toto2_gated_r61')})
        name='c30_r81_eight_phase_ultra_mae_rmse'
        correct[o],substituted[o]=a[name],b[name];cached[o]=prediction(R81,o,name)
        saved.update({f'{o}_correct':a[name],f'{o}_substituted':b[name]})
        print('Completed frozen-head slot comparison',o,flush=True)
    result={'within_pair_effect_correct_vs_substituted':comparison(cases,substituted,correct),
            'correct_weekday_head_vs_original_cached_head':comparison(cases,cached,correct),
            'vs_R65_selected':comparison(cases,{o:prediction(R65,o,'causal_selected') for o in ORIGINS},correct),
            'new_features':'Weekday-only clock/empirical, original clock offsets; no Sunday observations.',
            'legacy_inheritance':'Frozen foundation/upstream outputs may include Sunday; unchanged and labeled.',
            'exact_original_replay':False,'new_coefficients_searched':False,'accepted_upgrade':False,'official_submission':False}
    np.savez_compressed(HERE/'wiring_predictions.npz',**saved)
    write(out,result)
    print('Within-pair pooled gain:',result['within_pair_effect_correct_vs_substituted']['pooled']['gain_pct'])
    print('Vs original cached R81:',result['correct_weekday_head_vs_original_cached_head']['pooled']['gain_pct'])

if __name__=='__main__':main()
