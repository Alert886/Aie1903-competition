"""Post-freeze independent arithmetic audit; never reads confirmation truth."""
from pathlib import Path
import numpy as np
import race_core as r

def audit():
    r.guard();data=r.ev.Data();dev=r.read(r.ROOT/'runs/development.json');frozen=r.read(r.ROOT/'runs/frozen.json')
    assert r.sha(r.ROOT/'runs/development.json')==frozen['development_sha256']
    assert len(dev['rows'])==42 and len(dev['controls'])==6
    max_prediction=max_ratio=0.;checked=0;eligible=[]
    for row in dev['rows']+dev['controls']:
        pred={}
        for o in r.DEV:
            g=r.ev.load(r.G/f'{o}.npy')
            if row['control']:p=g+row['coefficients'][0]*g
            else:
                q=r.ev.load(r.ROOT/'runs/experts'/row['method']/f'{o}.npy')
                # Match the direct recipe's separate two-column arithmetic.
                p=g+np.stack([np.clip(q-g,-.5*g,.5*g),g],-1)@np.array(row['coefficients'])
            rec=row['predictions'][str(o)];assert r.sha(r.P/rec['path'])==rec['sha256']
            saved=r.ev.load(r.P/rec['path'])
            err=float(abs(p-saved).max());max_prediction=max(max_prediction,err);assert err<=1e-8
            pred[o]=p;checked+=1
        report=r.ev.evaluate(pred);ratios=np.array(report['ratios']);protected=[i for i in range(5) if i!=row['excluded']]
        err=float(abs(ratios-np.array(row['current']['ratios'])).max());max_ratio=max(max_ratio,err);assert err<1e-12
        expected=bool(row['method']==r.MAIN and not row['control'] and row['feasible'] and report['eligible'])
        assert expected==row['eligible_for_freeze']
        assert report['eligible']==row['actual_user_eligible']
        if expected:eligible.append(row)
    key=lambda x:(-(x['current']['metric_wins']==5),-round(x['current']['mean_gain_percent'],7),sum(v*v for v in x['coefficients']),x['name'])
    chosen=[]
    for row in sorted(eligible,key=key):
        if any(np.allclose(row['coefficients'],x['coefficients'],rtol=1e-9,atol=1e-10) for x in chosen):continue
        chosen.append(row)
        if len(chosen)==2:break
    assert [x['name'] for x in chosen]==[x['name'] for x in frozen['selected']]
    trace_max=0.;neighbors=0;native={o:r.forecast(o) for o in r.needed(r.DEV)}
    for o in r.DEV:
        trace=r.read(r.ROOT/'runs/neighbors'/f'{o}.json');query=native[o];out=query.copy()
        for cell_record in trace['main']:
            c=cell_record['query_cell'];rows=[]
            for n in cell_record['neighbors']:
                m=n['origin'];j=n['cell'];assert m+r.H-1<o and m in r.memory_origins(o)
                ix=np.array(n['aligned_residual_indices']);assert ix.shape==(289,) and ix[-1]==ix[0]
                np.testing.assert_array_equal(ix,(o-m+np.arange(289))%288)
                scale=max(data.values[m-256:m,j].mean(),1.)
                assert scale==n['history_scale']
                qscale=max(data.values[o-256:o,c].mean(),1.);assert qscale==n['query_scale']
                residual=(data.values[m:m+289,j]-native[m][:,j])/scale
                if n['keep']:rows.append(residual[ix])
                neighbors+=1
            assert len(rows)==cell_record['kept']
            correction=qscale*np.mean(np.array(rows),axis=0)
            out[:,c]=query[:,c]+np.clip(correction,-.5*query[:,c],.5*query[:,c])
        err=float(abs(out-r.ev.load(r.ROOT/'runs/experts'/r.MAIN/f'{o}.npy')).max())
        assert err<1e-8;trace_max=max(trace_max,err)
    report=dict(passed=True,fit_rows=48,replayed_predictions=checked,max_prediction_abs=max_prediction,
        max_metric_ratio_abs=max_ratio,main_neighbor_records=neighbors,main_trace_replay_max_abs=trace_max,
        mature_labels_only=True,clock289_verified=True,selected=[x['name'] for x in chosen],
        no_CONF_scores=True,source_sha256=r.sha(Path(__file__)),
        protocol_sha256=r.sha(r.ROOT/'protocol.json'),frozen_sha256=r.sha(r.ROOT/'runs/frozen.json'))
    r.write(r.ROOT/'runs/independent_audit.json',report);print('AUDIT_PASS',report,flush=True)

if __name__=='__main__':audit()
