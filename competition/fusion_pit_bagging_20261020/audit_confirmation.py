"""Post-freeze audit and fixed-coefficient seed diagnostics; no selection changes."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import bag_core as b
import confirm as c

def independent_point(q, u, events, ids):
    prior=np.column_stack([np.interp(np.linspace(.1,.9,99),np.arange(1,10)/10,q[:,h]) for h in range(289)])
    points=[]
    for selected in ids:
        weights=np.empty((60,289))
        for h in range(289):
            _,ix,count=np.unique(events[selected,h],return_inverse=True,return_counts=True)
            weights[:,h]=1/count[ix]
        weights/=weights.sum(0)
        mapped=np.column_stack([np.interp(u[selected,h],np.arange(1,10)/10,q[:,h]) for h in range(289)])
        values=np.maximum(np.concatenate([prior,mapped]),1.)
        mass=np.concatenate([np.full_like(prior,.5/99),.5*weights])/values
        order=np.argsort(values,axis=0,kind='stable')
        values=np.take_along_axis(values,order,axis=0)
        cum=np.cumsum(np.take_along_axis(mass,order,axis=0),axis=0)
        points.append(np.array([values[np.searchsorted(cum[:,h],cum[-1,h]/2,side='left'),h] for h in range(289)]))
    return np.array(points)

def main():
    c.release();b.guard();data=b.ev.Data()
    result=b.read(b.ROOT/'runs/confirmation.json')
    native=b.read(b.ROOT/'runs/future_native_verification.json')
    assert native['passed'] and native['reload_max_abs']==native['repeat_future_poison_max_abs']==0
    native_checks=[]
    for o in native['new_origins']:
        path=b.ROOT/'runs/future_native'/f'{o}.npy';meta=b.read(path.with_suffix('.json'))
        assert b.sha(path)==meta['sha256']
        x=np.ascontiguousarray(data.values[o-256:o].T,dtype=np.float32)
        assert hashlib.sha256(x.tobytes()).hexdigest()==meta['input_sha256']
        a=np.load(path,allow_pickle=False)
        assert a.shape==(9,217,289) and np.isfinite(a).all()
        native_checks.append(dict(origin=o,shape=list(a.shape),input_sha256=meta['input_sha256'],sha256=meta['sha256']))
    bank_checks=[]
    for o in b.CONF+[1728]:
        us=[];events=[]
        for m in b.base.memory_origins(o):
            assert m+289<=o
            u=b.base.pit(c.load_native(m),data.values[m:m+289].T)
            ix=(o-m+np.arange(289))%288
            assert ix[-1]==ix[0] and np.all(m+ix<o)
            us.append(u[:,ix]);events.append((m+ix[None,:])*217+np.arange(217)[:,None])
        u=np.concatenate(us);events=np.concatenate(events)
        ids=np.load(b.ROOT/'runs/future_banks'/f'{o}.npy',allow_pickle=False)
        np.testing.assert_array_equal(ids,b.banks(len(u),o))
        saved=np.stack([b.ev.load(b.ROOT/'runs/future_seeds'/str(s)/f'{o}.npy') for s in b.SEEDS])
        np.testing.assert_array_equal(saved.mean(0),b.ev.load(b.ROOT/'runs/future_points/point_bag'/f'{o}.npy'))
        q=c.load_native(o);error=0.
        for cell in [0,108,216]:
            z=independent_point(q[:,cell],u,events,ids[:,cell])
            np.testing.assert_allclose(z,saved[:,:,cell],rtol=1e-13,atol=0)
            error=max(error,float(abs(z-saved[:,:,cell]).max()))
        bank_checks.append(dict(origin=o,all_labels_mature=True,step289_clock_index_matches_first=True,
            random_banks_exact=True,point_average_exact=True,independent_cells=[0,108,216],max_point_abs=error))
    checks=[];sensitivity=[]
    for row in result['candidates']:
        coef=np.array(row['recipe']['coefficients']);pred={};maxerr=0.
        for o in b.ev.ALL+[1728]:
            points=b.ROOT/('runs/experts/point_bag' if o in b.DEV else 'runs/future_points/point_bag')
            prior=(b.PIT/'runs/experts/prior_mape' if o in b.DEV else b.ROOT/'runs/future_points/prior')
            point=b.ev.load(points/f'{o}.npy');p0=b.ev.load(prior/f'{o}.npy');g=b.ev.load(b.G/f'{o}.npy')
            d=np.clip(g/(g+1e6)*(point-p0),-.5*g,.5*g)
            z=g+np.stack([d,g],-1)@coef
            rec=row['predictions'][str(o)];assert b.sha(b.P/rec['path'])==rec['sha256']
            saved=b.ev.load(b.P/rec['path'])
            np.testing.assert_array_equal(z,saved);pred[o]=saved
            maxerr=max(maxerr,float(abs(z-saved).max()))
        reports={}
        for ref,path in [('current',b.G),('target',b.TARGET)]:
            reports[ref]={}
            for stage,origins in [('development',b.DEV),('confirmation',b.CONF),('all',b.ev.ALL)]:
                report=b.ev.evaluate(pred,origins,reference=path)
                np.testing.assert_array_equal(report['ratios'],row[ref][stage]['ratios'])
                reports[ref][stage]=report
        csv=b.P/row['official_csv']['path'];assert b.sha(csv)==row['official_csv']['sha256']
        frame=pd.read_csv(csv)
        assert frame.shape==(289,218) and frame.columns.tolist()==['timestamp']+list(data.columns)
        assert frame.timestamp.tolist()==data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist()
        np.testing.assert_allclose(frame.iloc[:,1:].to_numpy(),pred[1728],rtol=1e-14,atol=5.1e-11)
        exact=pd.DataFrame(pred[1728],columns=data.columns)
        exact.insert(0,'timestamp',data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S'))
        assert hashlib.sha256(exact.to_csv(index=False,float_format='%.10f').encode()).hexdigest()==b.sha(csv)
        dual=reports['current']['all']['eligible'] and reports['target']['all']['eligible']
        checks.append(dict(name=row['name'],max_prediction_abs=maxerr,reports=reports,dual_eligible=dual,
            cumulative_goal_met=bool(dual and reports['target']['all']['mean_gain_percent']>=1),
            official_csv_sha256=b.sha(csv),csv_shape=list(frame.shape)))
        seed_rows=[]
        for seed in b.SEEDS:
            seeded={}
            for o in b.ev.ALL:
                folder=b.ROOT/('runs/seeds' if o in b.DEV else 'runs/future_seeds')/str(seed)
                prior=(b.PIT/'runs/experts/prior_mape' if o in b.DEV else b.ROOT/'runs/future_points/prior')
                g=b.ev.load(b.G/f'{o}.npy')
                d=np.clip(g/(g+1e6)*(b.ev.load(folder/f'{o}.npy')-b.ev.load(prior/f'{o}.npy')),-.5*g,.5*g)
                seeded[o]=g+np.stack([d,g],-1)@coef
            seed_rows.append(dict(seed=seed,current=b.ev.evaluate(seeded,b.ev.ALL),
                target=b.ev.evaluate(seeded,b.ev.ALL,reference=b.TARGET)))
        sensitivity.append(dict(name=row['name'],coefficients=coef.tolist(),seeds=seed_rows))
    b.write(b.ROOT/'runs/confirmation_independent_audit.json',dict(passed=True,candidates=checks,
        native_checks=native_checks,bank_checks=bank_checks,source_sha256=b.sha(__file__),
        confirmation_sha256=b.sha(b.ROOT/'runs/confirmation.json'),frozen_sha256=b.sha(b.ROOT/'runs/frozen.json'),
        historical_exploration=True,no_refit=True,global_retention_requires_both_references_eligible=True))
    b.write(b.ROOT/'runs/confirmation_seed_sensitivity.json',dict(recipes=sensitivity,diagnostic_only=True,
        equal_five_seed_recipe_unchanged=True,no_selection_or_refit=True,source_sha256=b.sha(__file__)))
    print('CONFIRMATION_AUDIT_PASS',[(x['name'],x['dual_eligible'],x['cumulative_goal_met']) for x in checks],flush=True)

if __name__=='__main__':main()
