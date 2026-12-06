"""Independent arithmetic replay, metadata binding, and finite-search audit."""
from pathlib import Path
import sys, importlib.metadata
import numpy as np
import experiment as e

def calc(y,p):
    error=p-y; absolute=np.abs(error); rel=100*absolute/y
    return np.array([np.sum(absolute)/absolute.size,np.linalg.norm(error)/np.sqrt(error.size),
                     np.mean(rel),np.mean(rel[y>=300000]),np.mean(rel[y>=1000000])])

def main():
    e.verify();d=e.read(e.R/'development.json');f=e.read(e.R/'frozen.json')
    check=e.read(e.R/'check_protocol_v2.json')
    assert check['source_sha256']==e.sha(e.R/'check_v2.py')
    assert d['protocol_sha256']==f['protocol_sha256']==e.sha(e.R/'protocol.json')
    assert f['development_sha256']==e.sha(e.R/'development.json')
    assert d['CONF_read'] is False and f['CONF_read'] is False
    assert len(d['rows'])==42 and len({r['name'] for r in d['rows']})==42
    a=e.values();maxdiff=0.;replay=[]
    sys.path.insert(0,str(e.P/'lstm_scratch'));from lstm_lab.core import metrics,METRICS
    for row in d['rows']:
        ratios={key:[] for key in ['versus_stable','versus_target']}
        x=np.array(row['coefficients']);cfg=row['config']
        assert 0-e.TOL<=x[0]<=1+e.TOL and -.005-e.TOL<=x[1]<=.005+e.TOL
        for o in e.DEV:
            y=a[o:o+289];g=e.load_ref(e.G,o)
            delta=e.delta_for(a,o,g,cfg) if cfg['mode']!='calonly' else np.zeros_like(g)
            p=(1+x[1])*g+x[0]*delta
            assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
            canonical=metrics(y,p);independent=calc(y,p)
            np.testing.assert_allclose(independent,[canonical[k] for k in METRICS],rtol=1e-12,atol=1e-8)
            for key,folder in [('versus_stable',e.G),('versus_target',e.B)]:
                ratios[key].append(independent/calc(y,e.load_ref(folder,o)))
        actual=[]
        for key,rr in ratios.items():
            rr=np.stack(rr);saved=row[key];diff=float(abs(rr-np.array(saved['ratios'])).max());maxdiff=max(maxdiff,diff)
            assert diff<1e-12
            eligible=bool(rr.mean()<1-e.TOL and (rr.mean(0)<1-e.TOL).sum()>=4
                          and (rr.mean(1)<1-e.TOL).sum()>1.5 and rr.max()<=1.02+e.TOL)
            assert eligible==saved['eligible'];actual.append(eligible)
        assert row['eligible']==bool(row['feasible'] and all(actual))
        replay.append(dict(name=row['name'],eligible=row['eligible']))
    # This round produced no selected candidate; never generate CONF forecasts as a fallback.
    assert not any(r['eligible'] for r in d['rows']) and not f['selected']
    e.write(e.R/'audit_result.json',dict(passed=True,rows=42,forecast_replays=126,
        max_ratio_difference=maxdiff,canonical_metrics_consistent=True,selected=0,CONF_read=False,
        frozen_sha256=e.sha(e.R/'frozen.json'),audit_source_sha256=e.sha(Path(__file__)),
        environment=dict(python=sys.version,versions={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','torch']})))
    best=max(d['rows'],key=lambda r:r['versus_stable']['mean_gain_percent'])
    print('AUDIT_PASS',dict(replays=126,max_ratio_difference=maxdiff,best=best['name'],
        gain=best['versus_stable']['mean_gain_percent'],metric_wins=best['versus_stable']['metric_wins']))

if __name__=='__main__':main()
