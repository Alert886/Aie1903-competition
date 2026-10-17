"""Independent numerical audit of saved DEV files, no confirmation reads."""
import hashlib
import numpy as np
from moirai_run import ROOT,PROJECT,DEV,QUANTILES,configs,expert_name,sha,read,write,arrays,Data
from moirai_meta import guard,design,Scores
from lstm_lab.core import metrics,METRICS

p=guard();data=Data();native=[];expert_checks=[]
for cfg in configs():
    for o in DEV:
        path=ROOT/'runs/native'/cfg['name']/str(o)
        meta=read(path/'metadata.json');q=np.load(path/'all_native_quantiles.npy',allow_pickle=False)
        assert meta['protocol_sha256']==sha(ROOT/'protocol.json')
        assert sha(path/'all_native_quantiles.npy')==meta['native_quantiles_sha256']
        assert q.shape==(9,289,217) and np.isfinite(q).all() and (q>=0).all()
        assert meta['input_last_visible_row']==o-1 and meta['prediction_last_row']==o+288
        assert meta['prefix_sha256']==hashlib.sha256(np.ascontiguousarray(data.values[:o]).tobytes()).hexdigest()
        for quantile in QUANTILES:
            z=meta['registered_predictions'][str(quantile)]
            assert sha(PROJECT/z['path'])==z['sha256']
            a=np.load(PROJECT/z['path'],allow_pickle=False)
            assert np.array_equal(a,q[round(quantile*10)-1])
            expert_checks.append(dict(origin=o,expert=expert_name(cfg,quantile),exact_native_slice=True,sha256=z['sha256']))
        native.append(dict(origin=o,config=cfg['name'],seconds=meta['seconds'],peak_allocated_bytes=meta['peak_allocated_bytes'],native_sha256=meta['native_quantiles_sha256']))
mapping=[]
for o in [576,720,864,1008,1152,1439,1728]:
    for cfg in configs():
        # Synthetic timeline checks every origin; does not read any CONF targets/predictions.
        vals=np.arange(1800*2,dtype=float).reshape(1800,2)+1
        a,s=arrays(vals,o,cfg); vals[o:]=1e14; b,t=arrays(vals,o,cfg)
        assert np.array_equal(a,b) and np.array_equal(s,t)
        mapping.append(dict(origin=o,config=cfg['name'],future_inputs_excluded=True,last_visible_row=o-1,last_output_row=o+288))
rows=read(ROOT/'runs/screen.json');recomputed=[]
for row in rows:
    ratios=[]
    for o in DEV:
        base,d=design(row['expert'],o);rebuilt=np.maximum(base+d@np.array(row['coefficients']),0)
        info=row['predictions'][str(o)];saved=np.load(PROJECT/info['path'],allow_pickle=False)
        assert sha(PROJECT/info['path'])==info['sha256'] and np.array_equal(saved,rebuilt)
        m=metrics(data.values[o:o+289],saved);ref=metrics(data.values[o:o+289],base)
        ratios.append([m[k]/ref[k] for k in METRICS])
    rr=np.array(ratios);gain=100*(1-rr.mean());wins=int((rr.mean(0)<1-1e-8).sum())
    assert abs(gain-row['mean_gain_percent'])<1e-11 and wins==row['metric_wins']
    assert abs(max(0,100*(rr.max()-1))-row['worst_deterioration_percent'])<1e-10
    recomputed.append(dict(name=row['name'],mean_gain_percent=float(gain),metric_wins=wins,rebuild_exact=True))
# Gradient check away from optimizer kinks, including all five metrics.
name=expert_name(configs()[0],.3);designs=[design(name,o) for o in DEV]
y=np.stack([data.values[o:o+289] for o in DEV]);base=np.stack([a for a,d in designs]);d=np.stack([d for a,d in designs])
score=Scores(y,base,d);x=np.array([.012345,.001234]);v,g=score(x)
errs=[]
for j in range(2):
    eps=1e-7;step=np.eye(2)[j]*eps;fd=(score(x+step)[0]-score(x-step)[0])/(2*eps)
    errs.append(float(abs(fd-g[...,j]).max()))
assert max(errs)<.001
f=read(ROOT/'runs/frozen.json')
assert f['protocol_sha256']==sha(ROOT/'protocol.json') and f['screen_sha256']==sha(ROOT/'runs/screen.json')
write(ROOT/'runs/independent_audit.json',dict(passed=True,protocol_sha256=sha(ROOT/'protocol.json'),frozen_sha256=sha(ROOT/'runs/frozen.json'),
    native_calls=native,expert_predictions=expert_checks,meta_recomputations=recomputed,synthetic_indexing=mapping,
    gradient_max_errors=errs,CPU_smoke=read(ROOT/'smoke_cpu.json'),GPU_smoke=read(ROOT/'smoke_cuda.json'),
    CONF_read=False,historical_not_blind=True,all18_experts_available=True))
print('AUDIT_PASS',len(expert_checks),len(recomputed),'gradient',errs)
