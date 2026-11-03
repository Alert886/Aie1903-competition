"""Cell30 event-based expert corrections agreed by two past-time models."""
import os
os.environ['TRACK']='cell30'
from common import *
import lightgbm as lgb,time

OUT=ROOT.parent/'round25_cell30_20261103'
ORIGINS=[576,720,864,1008,1152,1439];ALL=ORIGINS+[1728]
NAMES=['timesfm_raw','timesfm_log','chronos_log','toto','pure_lstm','anti_fusion']
CONFIGS=[dict(name=f'{loss}_l{leaves}_a{amount}',loss=loss,leaves=leaves,amount=amount)
    for loss in ['equal','absolute'] for leaves in [4,8] for amount in [.5,1.]]

def load(o):
    with np.load(OUT/'prepared'/f'{o}.npz') as f:return {k:f[k] for k in f.files}

def features(d,o,b,p,spread):
    tile=lambda v:np.broadcast_to(v,b.shape);v=d.values[:o]
    x=[np.log1p(b)/14]+[np.log1p(p[...,i])/14 for i in range(6)]
    x += [np.clip((np.log1p(p[...,i])-np.log1p(b))/3,-3,3) for i in range(6)]
    x += [np.log1p(p).std(-1),tile(d.clock[o:o+289,0,None]),tile(d.clock[o:o+289,1,None]),tile(np.arange(289)[:,None]/288)]
    for n in [12,72,288]:x += [tile(np.log1p(v[-n:].mean(0))/14),tile(np.log1p(v[-n:].std(0))/14)]
    x += [tile(np.log((v[-12:].mean(0)+1)/(v[-288:].mean(0)+1))),np.log1p(seasonal(v,o))/14,
          np.clip(spread/np.maximum(b,1),0,5)]
    return np.stack(x,-1).clip(-10,10).astype('float32')

def prepare():
    d=Data();(OUT/'prepared').mkdir(parents=True,exist_ok=True);records=[]
    for o in ALL:
        paths=[ROOT.parent/f'round11_cell30_20261102/prepared/{o}.npz',ROOT.parent/f'round14_dense_cell30_20261102/prepared/{o}.npz',
            ROOT.parent/f'round11_cell30_20261102/selected/prediction_{o}.npy']
        with np.load(paths[0]) as f:a={k:f[k] for k in f.files}
        with np.load(paths[1]) as f:raw=f['p'][...,0]
        b=np.load(paths[2]);p=np.stack([raw,a['timesfm_log'],a['chronos_log'],a['toto'],a['pure'],a['anti']],-1)
        z=np.clip(p-b[...,None],-.05*b[...,None],.05*b[...,None]);x=features(d,o,b,p,a['toto_spread'])
        np.savez_compressed(OUT/'prepared'/f'{o}.npz',b=b,p=p,z=z,x=x,spread=a['toto_spread'],r06=a['b'],anti=a['anti'])
        records.append(dict(origin=o,sources=[dict(path=f.relative_to(ROOT.parent).as_posix(),sha256=sha(f)) for f in paths]))
    write(OUT/'inputs.json',dict(records=records,names=NAMES,data=d.fingerprint,source=sha(__file__)))

def support(o):
    previous=[s for s in ORIGINS if s<o]
    if not previous:return np.zeros(289,bool)
    clocks=np.unique(np.concatenate([np.arange(s,min(s+289,o)) for s in previous])%288)
    lead=max(min(289,o-s) for s in previous)
    return (np.arange(289)<lead)&np.isin((o+np.arange(289))%288,clocks)

def mature(d,aa,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);a=aa[s];rows.append((d.values[s:s+n],a['b'][:n],a['z'][:n],a['x'][:n],np.arange(s,s+n)))
    return None if not rows else dict(zip(['y','b','z','x','times'],[np.concatenate(v) for v in zip(*rows)]))

def action_features(x,b,z):
    n=b.size;act=z.shape[-1]
    return np.column_stack([np.repeat(x.reshape(n,-1),act,axis=0),
        np.tile(np.arange(act),n),np.clip((z/np.maximum(b[...,None],1)).reshape(-1),-.05,.05),
        (np.log1p(b[...,None]+z)/14).reshape(-1)]).astype('float32')

def benefit(y,b,z,w,loss):
    den=w.sum();base=metrics(y,b)
    # Scales and mask frequencies are fit on this training subset, never future labels.
    scales=np.array([(w*abs(b-y)).sum()/den,np.sqrt((w*(b-y)**2).sum()/den)])
    e0=b-y;e=b[...,None]+z-y[...,None];parts=[(abs(e)-abs(e0)[...,None])/scales[0],.5*(e*e-e0[...,None]**2)/scales[1]**2]
    for threshold in [0,3e5,1e6]:
        mask=y>0 if threshold==0 else y>=threshold
        share=(w*mask).sum()/den;scale=(w*mask*abs(e0)/np.maximum(y,1)).sum()/max((w*mask).sum(),1)
        assert share>0 and scale>0
        parts.append(mask[...,None]*(abs(e)-abs(e0)[...,None])/np.maximum(y[...,None],1)/(share*scale))
    weights=np.array([.2]*5 if loss=='equal' else [.3,.3,2/15,2/15,2/15])
    target=-sum(wt*term for wt,term in zip(weights,parts))
    return np.clip(target,-2,2)*100

def training_data(pack,cells,half,loss):
    take=(pack['times']//144)%2==half;y=pack['y'][take][:,cells];b=pack['b'][take][:,cells]
    z=pack['z'][take][:,cells];x=pack['x'][take][:,cells]
    tt=pack['times'][take];_,ix,count=np.unique(tt,return_inverse=True,return_counts=True)
    w=np.broadcast_to(1/count[ix,None],b.shape)
    return action_features(x,b,z),benefit(y,b,z,w,loss).reshape(-1),np.repeat(w.reshape(-1),6)

def train_model(pack,cells,half,loss,leaves):
    x,y,w=training_data(pack,cells,half,loss)
    params=dict(objective='regression',num_leaves=leaves,max_depth=2 if leaves==4 else 3,min_data_in_leaf=300,
        learning_rate=.04,lambda_l2=10.,verbosity=-1,num_threads=2,deterministic=True,force_col_wise=True,
        seed=42,feature_fraction=1.,bagging_fraction=1.)
    dataset=lgb.Dataset(x,label=y,weight=w,categorical_feature=[x.shape[1]-3],free_raw_data=True)
    return lgb.train(params,dataset,num_boost_round=64)

def choose(a,models,cells):
    b=a['b'][:,cells];x=action_features(a['x'][:,cells],b,a['z'][:,cells])
    score=np.minimum(*[m.predict(x,num_threads=2).reshape(*b.shape,6) for m in models])
    best=score.argmax(-1);value=np.take_along_axis(score,best[...,None],-1)[...,0]
    delta=np.take_along_axis(a['z'][:,cells],best[...,None],-1)[...,0]
    return np.where(value>0,delta,0),best,value

def assess(d,aa,ps,reference='b'):
    ss=[metrics(d.values[o:o+289],ps[o]) for o in ORIGINS];rr=[metrics(d.values[o:o+289],aa[o][reference]) for o in ORIGINS]
    c=compare(ss,rr);means={k:float(np.mean([s[k] for s in ss])) for k in KEYS}
    raw=sum(means[k]<np.mean([r[k] for r in rr]) for k in KEYS)
    leave=[compare([s for j,s in enumerate(ss) if j!=i],[r for j,r in enumerate(rr) if j!=i]) for i in range(6)]
    stable=all(q['metric_wins']>=4 and q['gain_percent']>0 for q in leave)
    return dict(scores=ss,mean_metrics=means,comparison=c,raw_metric_wins=int(raw),leave_one_out=leave,stable=stable,
        qualifies=bool(qualifies(c,6) and raw>=4 and stable))

def run():
    d=Data();aa={o:load(o) for o in ALL};OUT.mkdir(exist_ok=True)
    write(OUT/'protocol.json',dict(configs=CONFIGS,seed=42,source=sha(__file__),reference='Round11',track=TRACK,
        thresholds=THRESHOLDS,exposed_history=True,automatic_submission=False))
    cache={};rows=[]
    for cfg in CONFIGS:
        folder=OUT/'runs'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():rows.append(read(folder/'result.json'));continue
        start=time.monotonic();ps={};records=[]
        for o,a in aa.items():
            rec=dict(origin=o);pack=mature(d,aa,o)
            if pack is None or len(np.unique(pack['times']))<288:
                ps[o]=a['b'].copy();rec['fallback']=True
            else:
                key=(o,cfg['loss'],cfg['leaves']);modeldir=OUT/'models'/f'{cfg["loss"]}_l{cfg["leaves"]}'/str(o)
                if key not in cache:
                    modeldir.mkdir(parents=True,exist_ok=True);delta=np.zeros_like(a['b']);choices=np.zeros_like(delta,dtype=int);values=np.zeros_like(delta)
                    for group in range(5):
                        cells=np.arange(30)%5!=group;targets=~cells;models=[]
                        for half in range(2):
                            model=train_model(pack,cells,half,cfg['loss'],cfg['leaves']);path=modeldir/f'g{group}_h{half}.txt'
                            path.write_text(model.model_to_string(),encoding='utf-8');models.append(model)
                        delta[:,targets],choices[:,targets],values[:,targets]=choose(a,models,targets)
                    delta[~support(o)]=0
                    cache[key]=(delta,choices,values)
                delta,choices,values=cache[key];ps[o]=a['b']+cfg['amount']*delta
                rec.update(modeldir=modeldir.relative_to(OUT).as_posix(),last_label=int(pack['times'].max()),
                    changed_fraction=float((abs(delta)>0).mean()),chosen_counts=np.bincount(choices[abs(delta)>0],minlength=6).tolist())
            assert ps[o].shape==(289,30) and np.isfinite(ps[o]).all() and ps[o].min()>=0
            np.save(folder/f'prediction_{o}.npy',ps[o]);records.append(rec)
        row=dict(**cfg,records=records,seconds=time.monotonic()-start,vs_round11=assess(d,aa,ps),vs_round06=assess(d,aa,ps,'r06'))
        row['promoted']=row['vs_round11']['qualifies'];write(folder/'result.json',row);rows.append(row)
        write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==8))
        print('ROUND25',cfg['name'],row['vs_round11']['comparison'],'promoted',row['promoted'],flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);a=p.parse_args();globals()[a.command]()
