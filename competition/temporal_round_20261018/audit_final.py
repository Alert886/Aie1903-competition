"""Check fixed confirmation replay, raw-cache provenance, CSV and final acceptance."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import confirm_joint as c
j=c.j;R=j.R;P=j.P;e=j.e;t=j.t

def main(check_only=False):
    f,g=c.release();summary=j.read(R/'joint_confirmation.json')
    assert summary['joint_frozen_sha256']==j.sha(R/'joint_frozen.json')
    assert summary['global_frozen_sha256']==j.sha(R/'global_frozen.json')
    assert summary['no_refitting'] is True
    binding=j.read(R/'joint_confirmation_binding.json')
    for name,h in binding['files'].items():assert j.sha(P/name)==h,name
    runtime=j.read(t.ROOT/'runs/model_verification_joint_confirmation.json')
    assert runtime['passed'] and runtime['no_scoring']
    assert runtime['global_frozen_sha256']==j.sha(R/'global_frozen.json')
    data=t.c.Data();rows=[]
    for saved,recipe in zip(summary['rows'],f['selected']):
        assert saved['recipe']==recipe
        predictions={};max_prediction=0.
        for o in e.ALL+[1728]:
            p=c.fixed_prediction(o,recipe);record=saved['files'][str(o)];path=P/record['path']
            assert j.sha(path)==record['sha256'];expected=np.load(path,allow_pickle=False)
            delta=float(abs(p-expected).max());max_prediction=max(max_prediction,delta);assert delta==0
            predictions[o]=p
            if o not in e.DEV:
                for name in recipe['directions']:
                    if name in j.SHAPE:continue
                    provenance=t.ROOT/'runs/joint_provenance'/name/f'{o}.json';meta=j.read(provenance)
                    assert meta['global_frozen_sha256']==j.sha(R/'global_frozen.json')
                    assert meta['joint_frozen_sha256']==j.sha(R/'joint_frozen.json')
                    assert meta['original_forecast_meta_sha256']==j.sha(P/meta['original_forecast_meta'])
        for ref,folder in [('published',e.G),('target',e.B)]:
            for stage,origins in [('development',e.DEV),('confirmation',e.CONF),('all',e.ALL)]:
                actual=c.independent_report(predictions,origins,folder)
                np.testing.assert_allclose(actual['ratios'],saved[ref][stage]['ratios'],rtol=0,atol=1e-13)
                assert actual['eligible']==saved[ref][stage]['eligible']
                for o,ratios in zip(origins,actual['ratios']):
                    yy=data.values[o:o+289];metric=t.c.metrics(yy,predictions[o]);base=t.c.metrics(yy,e.load_ref(folder,o))
                    np.testing.assert_allclose(ratios,[metric[k]/base[k] for k in e.KEYS],rtol=0,atol=1e-12)
        qualifies=all(saved[ref]['all']['eligible'] for ref in ['published','target'])
        assert qualifies==saved['qualifies_upgrade']
        assert saved['one_percent_met']==bool(qualifies and saved['target']['all']['mean_gain_percent']>=1)
        csv=P/saved['official_csv']['path'];assert j.sha(csv)==saved['official_csv']['sha256']
        frame=pd.read_csv(csv,float_precision='round_trip')
        assert frame.shape==(289,218) and frame.columns.tolist()==['timestamp',*data.columns]
        assert frame.iloc[:,0].tolist()==data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist()
        value=frame.iloc[:,1:].to_numpy(dtype=float);assert np.isfinite(value).all() and (value>=0).all()
        csv_error=float(abs(value-predictions[1728]).max());assert csv_error<1e-7
        rows.append(dict(name=saved['name'],prediction_max_abs=max_prediction,csv_max_abs=csv_error,
            qualifies_upgrade=qualifies,one_percent_met=saved['one_percent_met']))
    assert len(summary['rows'])==len(f['selected'])
    assert summary['retained']==next((r['name'] for r in summary['rows'] if r['qualifies_upgrade']),None)
    result=dict(passed=True,rows=rows,source_sha256=j.sha(Path(__file__)),
        confirmation_sha256=j.sha(R/'joint_confirmation.json'),global_frozen_sha256=j.sha(R/'global_frozen.json'),
        canonical_metric_consistency=True,official_submission=False)
    if check_only:
        assert j.read(R/'joint_final_audit.json')==result
    else:
        j.write(R/'joint_final_audit.json',result)
    print('JOINT_FINAL_AUDIT_PASS',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true',help='Read-only replay and comparison to saved audit')
    main(p.parse_args().check)
