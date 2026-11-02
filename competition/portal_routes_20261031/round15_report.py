"""Independent replay, causal checks, metric checks and candidate export."""
from round15_grid_bias import *
import copy,platform,importlib.metadata

BRANCHES={'runs':'screen.json','conditioned':'conditioned.json','balanced':'balanced.json','grid_bias':'grid_bias.json'}

def main():
    d=Data();aa={o:load(o) for o in ALL};verified=[];count=0
    for branch,filename in BRANCHES.items():
        log=read(OUT/filename);assert log['complete']
        for row in log['rows']:
            ps={}
            for rec in row['records']:
                o=rec['origin'];b=aa[o]['b']
                if rec.get('fit') is False:p=b.copy()
                else:
                    assert rec['last_label']<o;beta=np.array(rec['beta'])
                    if branch=='grid_bias':
                        assert np.abs(beta).max()<=.030001
                        np.testing.assert_array_equal(rec['groups'],np.digitize(d.values[:o].mean(0),[1e4,1e5]));delta=b*beta
                    else:
                        assert np.abs(beta).max()<=.250001 and np.abs(beta).sum()<=.500001
                        z=basis(d,aa,o,row['mode']) if branch=='runs' else conditional_basis(d,aa,o,row['mode'] if branch=='conditioned' else 'joint')
                        delta=z@beta
                    delta[rec['support']:]=0;p=np.maximum(b+delta,1)
                assert p.shape==(289,273) and np.isfinite(p).all() and (p>=1).all()
                np.testing.assert_allclose(p,np.load(OUT/branch/row['name']/f'prediction_{o}.npy'),rtol=1e-12,atol=1e-8);ps[o]=p;count+=1
            check=assess(ps,aa)
            for key in ['scores','reference_scores']:
                np.testing.assert_allclose([[s[k] for k in KEYS] for s in check[key]],[[s[k] for k in KEYS] for s in row[key]],rtol=1e-12,atol=1e-9)
            assert check['qualifies']==row['qualifies'] and check['stable']==row['stable']
            np.testing.assert_allclose(list(check['comparison']['metric_gains'].values()),list(row['comparison']['metric_gains'].values()),rtol=0,atol=1e-9)
            verified.append(dict(branch=branch,name=row['name'],**check))
    origin=1008;changed=copy.deepcopy(d);changed.values[origin:]=1e12
    for mode in ['level','shape','recent','joint']:
        make=basis if mode!='joint' else conditional_basis
        zz={o:make(d,aa,o,mode) for o in ALL};altered={o:make(changed,aa,o,mode) for o in ALL if o<=origin}
        for o in altered:np.testing.assert_array_equal(zz[o],altered[o])
        for mature_fn in [mature,mature_full]:
            x=mature_fn(d,aa,zz,origin);y=mature_fn(changed,aa,altered,origin)
            for key in x:np.testing.assert_array_equal(x[key],y[key])
        if mode=='recent':np.testing.assert_array_equal(fit(x,.01)[0],fit(y,.01)[0])
        if mode=='shape':
            for o,z in zz.items():assert (abs(z.sum(0))<=1e-8*(aa[o]['b'].sum(0)[:,None]+1)).all()
    np.testing.assert_array_equal(np.digitize(d.values[:origin].mean(0),[1e4,1e5]),np.digitize(changed.values[:origin].mean(0),[1e4,1e5]))
    y=d.values[origin:origin+289];b=aa[origin]['b'];beta=np.full(CELLS,.001);measure=bias_measure(y,b,np.ones(289));v,g=measure(beta)
    np.testing.assert_allclose(v,[metrics(y,b*(1+beta))[k]/metrics(y,b)[k] for k in KEYS],rtol=1e-12)
    for j in [0,136,272]:
        e=np.eye(CELLS)[j]*1e-6;np.testing.assert_allclose((measure(beta+e)[0]-measure(beta-e)[0])/2e-6,g[:,j],rtol=1e-4,atol=1e-7)
    diag=[]
    for o in ORIGINS:
        y=d.values[o:o+289];b=aa[o]['b'];e=b-y;percentage=abs(e)/np.maximum(y,1)*(y>0)
        for label,mask in [('zero',y==0),('tiny_positive',(y>0)&(y<100)),('100_to_1e4',(y>=100)&(y<1e4)),('1e4_to_1e5',(y>=1e4)&(y<1e5)),('ge_1e5',y>=1e5)]:
            diag.append(dict(origin=o,group=label,n=int(mask.sum()),mape_share_percent=float(percentage[mask].sum()/percentage.sum()*100),squared_error_share_percent=float((e[mask]**2).sum()/(e**2).sum()*100),signed_bias=float(e[mask].mean())))
    eligible=[r for r in verified if r['qualifies']]
    chosen=max(eligible,key=lambda r:(r['stable'],r['comparison']['metric_wins']==5 and r['raw_metric_wins']==5,r['comparison']['gain_percent'])) if eligible else None
    exported=None
    if chosen:
        folder=OUT/'submissions';folder.mkdir(exist_ok=True);p=np.load(OUT/chosen['branch']/chosen['name']/'prediction_1728.npy')
        target=folder/'grid273_FULL_FUSION_ROUND15.csv';csv(d,p,target)
        frame=pd.read_csv(target);assert frame.shape==(289,274) and frame.columns.tolist()==['timestamp',*d.columns]
        assert frame.timestamp.tolist()==d.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist()
        np.testing.assert_allclose(frame[d.columns],p,rtol=1e-12,atol=1e-8)
        exported=dict(file=target.name,sha256=sha(target),selected=chosen['name'],different_from_reference=not np.array_equal(p,aa[1728]['b']))
    write(OUT/'comparison.json',dict(rows=verified,qualified=[r['name'] for r in eligible],selected=chosen,exported=exported,official_submission=False,exposed_history=True))
    write(OUT/'verification.json',dict(experiments=len(verified),arrays_replayed=count,all_predictions_replayed=True,new_features_and_training_inputs_future_invariant=True,
        deterministic_refit_invariant=True,bias_metrics_and_gradient_checked=True,raw_shape_directions_sum_zero=True,
        data=d.fingerprint,diagnosis=diag,dependencies=dict(python=platform.python_version(),**{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy']}),
        source={p.name:sha(p) for p in ROOT.glob('round15_*.py')}))
    print('ROUND15',len(verified),'experiments;',count,'arrays; qualified',[r['name'] for r in eligible],'exported',exported,flush=True)

if __name__=='__main__':main()
