"""Conditional burst probability + severity, with a static-state ablation."""
from round30_cpu import *
from round30_direct import feature as old_feature
from scipy.stats import rankdata

OUT=ROOT.parent/'round32_cell30_20261103'
STATIC=[0,1,2,3,4,11,12,13]
CONFIGS=[dict(name=f'leaves{n}',leaves=n) for n in [7,15]]

def feature(d,o):
    a=old_feature(d,o);v=d.values[:o];base=a['b'];tile=lambda z:np.broadcast_to(z,base.shape)
    extras=[];q90=np.quantile(v,.9,axis=0);level=np.maximum(np.median(v,axis=0),1)
    for n in [1,3,12,36]:
        extras.extend([tile(np.log1p(v[-n:].max(0))/14),tile((v[-n:]>q90).mean(0)),
            tile(np.clip((v[-n:].mean(0)-v[-n-12:-12].mean(0))/level,-5,5))])
    recent=v[-72:]>q90;duration=np.zeros(30)
    for c in range(30):
        for value in recent[::-1,c]:
            if not value:break
            duration[c]+=1
    extras.append(tile(duration/72))
    network=(v[-72:]>q90).mean(1)
    for n in [1,6,36]:extras.append(np.full_like(base,network[-n:].mean()))
    for n in [3,12,36]:extras.append(tile(np.clip(np.log((v[-n:].mean(0)+1)/(v[-288-n:-288].mean(0)+1)),-3,3)))
    a['x']=np.concatenate([a['x'][...,:-1],np.stack(extras,-1),a['x'][...,-1:]],-1)
    a['threshold']=np.maximum(1e6,1.5*base)
    return a

def prepare(d):
    allorigins=sorted(set(range(312,1728,24))|set(ALL));cache={s:feature(d,s) for s in allorigins}
    packs={};aa={o:cache[o] for o in ALL}
    for o in ALL:
        rows=[]
        for s in range(312,o,24):
            a=cache[s];h=np.arange(0,min(289,o-s),12);t=s+h
            rows.append((d.values[t],a['b'][h],a['x'][h],a['threshold'][h],t))
        packs[o]=dict(zip(['y','b','x','threshold','t'],[np.concatenate(v) for v in zip(*rows)]))
        assert packs[o]['t'].max()<o
    return aa,packs

def matrix(x,mode):
    flat=x.reshape(-1,x.shape[-1])
    return flat[:,STATIC+[x.shape[-1]-1]] if mode=='static' else flat

def train(x,target,w,cfg,objective,alpha=None):
    params=dict(objective=objective,num_leaves=cfg['leaves'],min_data_in_leaf=100,learning_rate=.03,lambda_l2=20.,
        verbosity=-1,num_threads=4,seed=42,deterministic=True,force_col_wise=True)
    if alpha is not None:params['alpha']=alpha
    return lgb.train(params,lgb.Dataset(x,label=target,weight=w,categorical_feature=[x.shape[-1]-1]),num_boost_round=128)

def train_models(pack,take,cfg,folder):
    y=pack['y'][take];b=pack['b'][take];threshold=pack['threshold'][take];x=pack['x'][take]
    w=weights(pack['t'][take]).ravel();event=(y>threshold).ravel();assert event.any() and (~event).any()
    names=['prob_static','prob_full']+[state+'_'+label for state in ['normal','burst'] for label in ['q20','q50','q80','mean']]
    if (folder/'fit.json').exists() and all((folder/(name+'.txt')).exists() for name in names):
        info=read(folder/'fit.json')
        assert info['last_label']==int(pack['t'][take].max()) and info['training_events']==int(event.size) and info['burst_events']==int(event.sum())
        np.testing.assert_allclose(info['scales'],two(y,b,w.reshape(y.shape)),rtol=1e-12)
        return {name:lgb.Booster(model_str=(folder/(name+'.txt')).read_text(encoding='utf-8')) for name in names},info
    models={}
    for mode in ['static','full']:models['prob_'+mode]=train(matrix(x,mode),event.astype(int),w,cfg,'binary')
    flat=matrix(x,'full');target=((y-b)/1e6).ravel()
    for state,mask in [('normal',~event),('burst',event)]:
        assert mask.sum()>=100
        for label,q in [('q20',.2),('q50',.5),('q80',.8),('mean',None)]:
            models[state+'_'+label]=train(flat[mask],target[mask],w[mask],cfg,'regression' if q is None else 'quantile',q)
    folder.mkdir(parents=True,exist_ok=True)
    for name,model in models.items():(folder/f'{name}.txt').write_text(model.model_to_string(),encoding='utf-8')
    info=dict(prior=float(np.average(event,weights=w)),scales=two(y,b,w.reshape(y.shape)).tolist(),last_label=int(pack['t'][take].max()),
        training_events=int(event.size),burst_events=int(event.sum()))
    write(folder/'fit.json',info);return models,info

def components(a,models,info,step):
    b=a['b'];threshold=a['threshold'];flat=matrix(a['x'],'full');result=dict(b=b,threshold=threshold,prior=np.array(info['prior']),scales=np.array(info['scales']))
    for mode in ['static','full']:result['prob_'+mode]=np.clip(models['prob_'+mode].predict(matrix(a['x'],mode),num_iteration=step,num_threads=4).reshape(b.shape),1e-5,1-1e-5)
    for state in ['normal','burst']:
        values=[]
        for label in ['q20','q50','q80','mean']:
            p=np.maximum(0,b+1e6*models[state+'_'+label].predict(flat,num_iteration=step,num_threads=4).reshape(b.shape))
            p=np.minimum(p,threshold) if state=='normal' else np.maximum(p,threshold)
            values.append(p)
        result[state+'_q']=np.maximum.accumulate(np.stack(values[:3]),axis=0);result[state+'_mean']=values[-1]
    return result

def cdf(q,p):
    levels=np.array([0,.2,.5,.8,1.]);v=np.concatenate([q[:1],q,q[-1:]],0);value=np.zeros_like(p)
    for j in range(4):
        length=v[j+1]-v[j];fraction=np.clip((p-v[j])/np.maximum(length,1e-9),0,1)
        fraction=np.where(length==0,(p>=v[j]).astype(float),fraction)
        value+=(levels[j+1]-levels[j])*fraction
    return value

def action(a,mode,kind):
    probability=a['prob_'+mode];mean=(1-probability)*a['normal_mean']+probability*a['burst_mean']
    lo=np.zeros_like(mean);hi=np.maximum(a['burst_q'][-1],mean);mw=1. if kind=='median' else .5
    scales=a['scales']
    for _ in range(42):
        p=(lo+hi)/2;f=(1-probability)*cdf(a['normal_q'],p)+probability*cdf(a['burst_q'],p)
        g=mw*(2*f-1)/scales[0]+(1-mw)*(p-mean)/scales[1]**2
        hi=np.where(g>=0,p,hi);lo=np.where(g>=0,lo,p)
    return (lo+hi)/2

def quality(y,prob,threshold,prior):
    truth=(y>threshold).ravel();p=prob.ravel();positive=int(truth.sum());negative=len(p)-positive
    auc=None if positive==0 or negative==0 else float((rankdata(p)[truth].sum()-positive*(positive+1)/2)/(positive*negative))
    alarm=np.zeros(len(p),bool);alarm[np.argsort(-p,kind='stable')[:max(1,int(np.ceil(.1*len(p))))]]=True
    return dict(events=int(len(p)),positives=positive,auc=auc,brier=float(np.mean((p-truth)**2)),
        constant_prior_brier=float(np.mean((prior-truth)**2)),precision_top10=float(truth[alarm].mean()),
        recall_top10=float((truth&alarm).sum()/max(positive,1)),alarm_false_positives=int((alarm&~truth).sum()))

def validation_pack(d,baseline,features,o,cut):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        t=np.arange(max(s,cut),min(s+289,o))
        if not len(t):continue
        h=t-s;a=features[s]
        rows.append((d.values[t],a['b'][h],baseline[s]['b'][h],a['x'][h],a['threshold'][h],t))
    if not rows:return None
    result=dict(zip(['y','b','reference','x','threshold','t'],[np.concatenate(v) for v in zip(*rows)]))
    assert result['t'].min()>=cut and result['t'].max()<o
    return result

def run(directory=OUT,configs=CONFIGS,steps=(64,128),preparation=prepare,trainer=train_models,decoder=components):
    out=Path(directory);d=Data();baseline=load();aa,packs=preparation(d);out.mkdir(parents=True,exist_ok=True);rows=[];classification=[]
    write(out/'protocol.json',dict(configs=configs,source=sha(__file__),data=d.fingerprint,steps=list(steps),amounts=[.25,.5,1.],
        kinds=['median','dual'],routes=['replace','state_delta'],threshold='max(1e6,1.5*prefix seasonal)',seed=42,automatic_submission=False))
    for cfg in configs:
        outputs={(step,kind,route,amount,guard):{} for step,kind,route,amount,guard in itertools.product(steps,['median','dual'],['replace','state_delta'],[.25,.5,1.],['direct','guarded'])};records=[]
        for o in ALL:
            pack=packs[o];unique=np.unique(pack['t']);cut=unique[-len(unique)//3];take=pack['t']<cut;valid=~take
            folder=out/'models'/cfg['name']/str(o)
            # Inner train fits no late labels. Its validation controls deployment, not hyperparameter expansion.
            inner,innerinfo=trainer(pack,take,cfg,folder/'inner')
            models,info=trainer(pack,np.ones(len(pack['t']),bool),cfg,folder/'full')
            validation=validation_pack(d,baseline,aa,o,int(cut))
            record=dict(origin=o,cut=int(cut),last_label=info['last_label'],validation_reference='Round11',
                validation_available=validation is not None,decisions=[])
            for step in steps:
                part=decoder(aa[o],models,info,step);iv=None if validation is None else decoder(validation,inner,innerinfo,step)
                dest=out/'components'/cfg['name'];dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/f'{o}_s{step}.npz',**part)
                if o in ORIGINS:
                    y=d.values[o:o+289]
                    for lo,hi,label in [(0,12,'0-1h'),(12,72,'1-6h'),(72,289,'6-24h'),(0,289,'all')]:
                        for mode in ['static','full']:classification.append(dict(config=cfg['name'],step=step,origin=o,band=label,mode=mode,
                            **quality(y[lo:hi],part['prob_'+mode][lo:hi],part['threshold'][lo:hi],info['prior'])))
                for kind in ['median','dual']:
                    full_action=action(part,'full',kind);static_action=action(part,'static',kind)
                    if iv is not None:iv_full=action(iv,'full',kind);iv_static=action(iv,'static',kind)
                    for route,amount in itertools.product(['replace','state_delta'],[.25,.5,1.]):
                        b=baseline[o]['b']
                        p=(1-amount)*b+amount*full_action if route=='replace' else np.maximum(0,b+amount*np.clip(full_action-static_action,-.5*b,.5*b))
                        ratios=None;good=False
                        if iv is not None:
                            vb=validation['reference']
                            vp=(1-amount)*vb+amount*iv_full if route=='replace' else np.maximum(0,vb+amount*np.clip(iv_full-iv_static,-.5*vb,.5*vb))
                            ratios=two(validation['y'],vp,weights(validation['t']))/two(validation['y'],vb,weights(validation['t']))
                            good=bool((ratios<1).all())
                        key=(step,kind,route,amount)
                        outputs[*key,'direct'][o]=p;outputs[*key,'guarded'][o]=p if good else b.copy()
                        record['decisions'].append(dict(step=step,kind=kind,route=route,amount=amount,ratios=None if ratios is None else ratios.tolist(),accepted=good))
            records.append(record);write(out/'records'/cfg['name']/f'{o}.json',record);print('BURSTS32',cfg['name'],o,flush=True)
        for key,preds in outputs.items():
            step,kind,route,amount,guard=key;name=f'{cfg["name"]}_s{step}_{kind}_{route}_a{amount}_{guard}'
            folder=out/'runs'/name;folder.mkdir(parents=True,exist_ok=True)
            for o,p in preds.items():
                assert p.shape==(289,30) and np.isfinite(p).all() and p.min()>=0;np.save(folder/f'prediction_{o}.npy',p)
            row=dict(name=name,config=cfg['name'],step=step,kind=kind,route=route,amount=amount,guard=guard,report=assess(d,baseline,preds))
            rows.append(row);write(folder/'result.json',row)
        write(out/'screen.json',dict(rows=rows,complete=len(rows)==len(configs)*len(steps)*2*2*3*2));write(out/'classification.json',classification)

if __name__=='__main__':run()
