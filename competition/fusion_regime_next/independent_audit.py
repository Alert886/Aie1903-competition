"""Post-freeze validation with independent metric and historical-feature formulas."""
import numpy as np
import pandas as pd
import regime_run as r

def independent(y,p):
    error=np.abs(np.asarray(y,np.float64)-p)
    return np.array([error.mean(),np.sqrt(np.square(error).mean()),100*np.mean(error/y),
                     100*np.mean(error[y>=300000]/y[y>=300000]),100*np.mean(error[y>=1000000]/y[y>=1000000])])

def main():
    r.assert_registered();data=r.Data();f=r.read(r.ROOT/'runs/frozen.json');c=r.read(r.ROOT/'runs/confirmation.json')
    assert c['frozen_sha256']==r.sha(r.ROOT/'runs/frozen.json') and c['source_sha256']==r.sha(r.__file__)
    checks=[];maximum_metric_error=0.;maximum_rebuild_error=0.
    for recipe,result in zip(f['selected'],c['results']):
        assert recipe['name']==result['name'];name=recipe['name'];weights=np.asarray(recipe['coefficients'])
        for seed in ['mean','42','1903','2026','equal_average']:
            folder=r.ROOT/f'runs/final/{name}' if seed=='mean' else r.ROOT/f'runs/sensitivity/{name}/{seed}'
            expected_report=result['all_six'] if seed=='mean' else result['sensitivity'][seed]['all_six'];ratio=[]
            for o in r.ALL+[1728]:
                saved=np.load(folder/f'{o}.npy',allow_pickle=False)
                rebuilt=np.mean([r.predict(recipe,o,str(s)) for s in r.SEEDS],axis=0) if seed=='equal_average' else r.predict(recipe,o,seed)
                difference=float(np.max(abs(saved-rebuilt)));assert difference==0;maximum_rebuild_error=max(maximum_rebuild_error,difference)
                assert saved.shape==(289,217) and np.isfinite(saved).all() and (saved>=0).all()
                if o==1728:continue
                y=data.values[o:o+289];m=independent(y,saved);ref=independent(y,r.arrays(o)['current']);ratio.append(m/ref)
                expected=next(row for row in expected_report['folds'] if row['origin']==o)
                err=float(np.max(abs(m-np.array([expected['metrics'][k] for k in r.METRICS]))));assert err<1e-8
                maximum_metric_error=max(maximum_metric_error,err)
                # Independently index the two historical windows to catch accidental lag drift.
                base,d,names,mix,obs,gates=r.design(o,recipe['family'],recipe['regime'],seed if seed!='equal_average' else 'mean')
                loghistory=np.log1p(data.values[:o]);recent=loghistory[o-72:o];past=loghistory[o-360:o-72]
                value=np.log((np.sqrt(np.var(np.diff(recent,axis=0),axis=0))+.05)/(np.sqrt(np.var(np.diff(past,axis=0),axis=0))+.05))
                assert np.max(abs(obs['volatility']-value))<1e-12
                assert np.max(abs(gates.sum(-1)-1))<1e-12 and weights[:mix].reshape(-1,3).sum(0).max()<=.35+1e-8
                assert np.max(abs(weights[mix:]))<=.015+1e-8
                if seed!='mean':
                    *_,mean_obs,mean_gate=r.design(o,recipe['family'],recipe['regime'],'mean')
                    assert np.array_equal(mean_gate,gates)
            gains=100*(1-np.mean(ratio,axis=0))
            assert np.max(abs(gains-np.array([expected_report['metric_gain_percent'][k] for k in r.METRICS])))<1e-9
            csv=folder/'candidate.csv';frame=pd.read_csv(csv,parse_dates=['timestamp']);a=frame[data.columns].to_numpy()
            assert frame.shape==(289,218) and frame.columns.tolist()==['timestamp',*data.columns]
            assert pd.DatetimeIndex(frame.timestamp).equals(data.timestamps[1728:])
            np.testing.assert_allclose(a,np.load(folder/'1728.npy'),rtol=1e-12,atol=1e-8)
            checks.append({'candidate':name,'seed':seed,'origins':r.ALL+[1728],'shape_valid':True,'csv_sha256':r.sha(csv),
                           'metric_and_rebuild_match':True,'gate_seed_panel_fixed':True})
    cli=r.ROOT/'runs/cli_rebuild.csv';cli_check=None
    if cli.exists():
        assert r.sha(cli)==r.sha(r.ROOT/f'runs/final/{f["selected"][0]["name"]}/candidate.csv')
        cli_check={'bitwise_csv_match':True,'sha256':r.sha(cli)}
    r.write(r.ROOT/'runs/independent_audit.json',{'checks':checks,'maximum_metric_error':maximum_metric_error,'maximum_rebuild_error':maximum_rebuild_error,
            'cli':cli_check,'source_sha256':r.sha(__file__),'regime_source_sha256':r.sha(r.__file__),'data':data.fingerprint})
    print('Independent metrics, historical indexing, fixed-seed routing, 70 reconstructions and CSV checks passed.')

if __name__=='__main__':main()
