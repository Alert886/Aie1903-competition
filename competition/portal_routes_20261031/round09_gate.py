"""Grid273: cached experts, separated Toto decision and confidence, causal gate.

This is a fusion experiment, never a pure LSTM. Outer historical folds are
already exposed. The portal's hidden scores are never inputs to fitting.
"""
import argparse, os
os.environ['TRACK']='grid273'
from common import *

ORIGINS=[576,720,864,1008,1152,1439]
ALL=ORIGINS+[1728]
OUT=ROOT.parent/'round09_20261102'

def load(o):
    with np.load(OUT/'prepared'/f'{o}.npz') as f:return {k:f[k] for k in f.files}

def correction_basis(a,quantiles=False):
    b=a['b'];delta=np.clip(a['delta'],-.1*b,.1*b)
    low=1/(1+(b/1e4)**2);high=1-1/(1+(b/1e5)**2);mid=1-low-high
    xs=[np.maximum(delta,0)*r for r in [low,mid,high]]+[np.minimum(delta,0)*r for r in [low,mid,high]]
    xs += [(a['m']-b)/(1+(b/t)**4) for t in [100,1000,10000,100000]]
    if quantiles:xs += [np.clip(a['q'][j]-b,-.5*b,.5*b) for j in [2,4,6]]
    return np.stack(xs,-1)

def feature(prefix,o,b,q,p,m,clock):
    """No future labels, including the 289th seasonal position."""
    assert len(prefix)==o
    norm=np.log1p(1e5)
    xs=[np.log1p(b)/norm,np.log1p(p)/norm,np.log1p(m)/norm,
        (np.log1p(p)-np.log1p(b)).clip(-8,8)/4,
        (np.log1p(m)-np.log1p(b)).clip(-8,8)/4]
    for j in [0,2,4,6,8]:xs.append(np.log1p(q[j])/norm)
    xs.extend([(q[6]-q[2])/(b+1e4),(q[8]-q[4])/(q[4]-q[0]+1e4),
        (q==0).mean(0),np.broadcast_to(np.arange(289)[:,None]/288,b.shape)])
    for j in range(2):xs.append(np.broadcast_to(clock[o:o+289,j,None],b.shape))
    for n in [12,72,288]:
        v=prefix[-n:]
        for a in [np.log1p(v.mean(0))/norm,(v==0).mean(0),(v<1e4).mean(0)]:
            xs.append(np.broadcast_to(a,b.shape))
    s=seasonal(prefix,o)
    xs.extend([np.log1p(s)/norm,(np.log1p(s)-np.log1p(b)).clip(-8,8)/4])
    # Percentage-error risk depends on rare SMALL POSITIVE values, not just
    # zero frequency. Zeros are excluded by the official MAPE definition.
    for n in [288,o]:
        v=prefix[-n:];positive=v>0;den=positive.sum(0).clip(1)
        inverse=np.where(positive,1/np.maximum(v,1),0).sum(0)/den
        harmonic=1/np.maximum(inverse,1e-12)
        for stat in [np.log1p(harmonic)/norm,((v>0)&(v<100)).sum(0)/den,
            ((v>0)&(v<1000)).sum(0)/den]:xs.append(np.broadcast_to(stat,b.shape))
    return np.stack(xs,-1).clip(-10,10).astype('float32')

def prepare():
    d=Data();cache=OUT/'cache';folder=OUT/'prepared';folder.mkdir(parents=True,exist_ok=True)
    for o in ALL:
        b=np.load(ROOT.parent/'round07_20261102/reference/grid273/fusion'/f'prediction_{o}.npy')
        p=np.load(ROOT.parent/'round07_20261102/selected'/f'prediction_{o}.npy')
        q=np.load(cache/'toto25b_fixed_20261101'/f'quantiles_{o}.npy')
        step=250 if o<1008 else 1500
        members=[np.load(cache/f'round08_mape_20261102/lstm/mape_direct/s{s}/{o}/prediction{step}.npy') for s in [42,1903,2026]]
        m=np.exp(np.mean(np.log(np.maximum(members,1e-12)),axis=0))
        old=np.load(cache/'reference_recovery_20261101'/f'latest_{o}.npy')
        paired=np.load(cache/'paired_decision_20261101'/f'prediction_{o}.npy')
        x=feature(d.values[:o],o,b,q,p,m,d.clock)
        assert q.shape==(9,289,273) and (np.diff(q,axis=0)>=-1e-5).all()
        np.savez_compressed(folder/f'{o}.npz',b=b,q=q,p=p,m=m,delta=paired-old,x=x)
    altered=d.values.copy();altered[720:]=123456789.
    a=load(720);np.testing.assert_array_equal(a['x'],feature(altered[:720],720,a['b'],a['q'],a['p'],a['m'],d.clock))
    write(OUT/'preparation.json',dict(data=d.fingerprint,source=sha(__file__),feature_future_invariance=True,
        forecasts={str(o):sha(folder/f'{o}.npz') for o in ALL},
        inherited_toto_delta='paired Toto output minus its pre-Toto anchor; downstream corrections frozen',
        mape_member_rule='geometric three seeds;250 before1008,1500 otherwise',exposed_history=True))

def assess(ps):
    d=Data();scores=[evaluate(d,o,ps[o]) for o in ORIGINS];ref=[evaluate(d,o,load(o)['b']) for o in ORIGINS]
    c=compare(scores,ref)
    return dict(comparison=c,scores=scores,qualifies=qualifies(c,6),
        all_five=c['metric_wins']==5 and c['fold_wins']>3 and c['worst_regression']<=2,
        mean_metrics={k:float(np.mean([s[k] for s in scores])) for k in KEYS})

def fixed(a,cfg):
    b,q,m=a['b'],a['q'],a['m']
    if cfg['kind']=='ablation':return np.maximum(b+cfg['multiple']*a['delta'],0)
    # Predictive risk proxy, never the unknown true flow.
    risk=b if cfg['risk']=='base' else np.maximum(b,q[8]) if cfg['risk']=='upper' else np.sqrt(b*np.maximum(q[4],1))
    w=1/(1+(risk/cfg['threshold'])**cfg['power'])
    if cfg.get('uncertainty'):
        w=w*(q[8]-q[0])/(q[8]+1e4)
    low=(1-w)*b+w*m
    # Separate quantile location, correction size, and uncertainty attenuation.
    expert=q[cfg['quantile']]
    reliability=1/(1+cfg.get('shrink',1)*(q[6]-q[2])/(b+1e4))
    delta=cfg['weight']*reliability*np.clip(expert-b,-.5*b,.5*b)
    return np.maximum(low+(1-w)*delta,0)

def screen():
    import itertools
    d=Data();arrays={o:load(o) for o in ALL};refs=[evaluate(d,o,arrays[o]['b']) for o in ORIGINS]
    configs=[dict(kind='ablation',multiple=k) for k in [-1,0,1,3]]
    configs += [dict(kind='fixed',risk=r,threshold=t,power=p,quantile=q,weight=w,shrink=1)
        for r,t,p,q,w in itertools.product(['base','upper','geomean'],[100,1000,10000,30000],[2,4],[2,4,6],[0,.25,.75]) if not(w==0 and q!=4)]
    rows=[]
    for i,cfg in enumerate(configs):
        scores=[evaluate(d,o,fixed(arrays[o],cfg)) for o in ORIGINS];c=compare(scores,refs)
        row=dict(id=i,config=cfg,comparison=c,qualifies=qualifies(c,6),all_five=c['metric_wins']==5 and c['fold_wins']>3 and c['worst_regression']<=2,
            mean_metrics={k:float(np.mean([s[k] for s in scores])) for k in KEYS})
        rows.append(row)
    ranked=sorted(rows,key=lambda r:(r['all_five'],r['qualifies'],r['comparison']['gain_percent']),reverse=True)
    write(OUT/'fixed_screen.json',dict(rows=rows,ranked=ranked,source=sha(__file__),exposed_history=True))
    chosen=ranked[0];folder=OUT/'fixed_selected';folder.mkdir(exist_ok=True)
    for o,a in arrays.items():np.save(folder/f'prediction_{o}.npy',fixed(a,chosen['config']))
    print(json.dumps(dict(best=chosen,ablation=rows[:4]),ensure_ascii=False),flush=True)

def diagnose():
    d=Data();records=[]
    for o in ORIGINS:
        a=load(o);y=d.values[o:o+289]
        for label,mask in [('tiny',(y>0)&(y<1e4)),('mid',(y>=1e4)&(y<1e5)),('large',y>=1e5)]:
            records.append(dict(origin=o,bucket=label,n=int(mask.sum()),
                mape={k:float(np.mean(abs(a[k][mask]-y[mask])/y[mask])*100) for k in ['b','p','m']},
                toto_zero_rate=float((a['q'][4][mask]==0).mean()),
                current_delta_relative=float(np.mean(abs(a['delta'][mask])/(a['b'][mask]+1)))))
    write(OUT/'diagnostics.json',dict(rows=records,truth_buckets_diagnostic_only=True))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('command',choices=['prepare','screen','diagnose']);args=a.parse_args()
    globals()[args.command]()
