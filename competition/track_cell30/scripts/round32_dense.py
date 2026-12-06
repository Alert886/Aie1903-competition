"""Dense near-horizon labels and separate risk classifiers by forecast lead."""
import round32_bursts as core
from round32_bursts import *
OUT=core.OUT/'dense'
BANDS=[(0,12),(12,72),(72,289)]

def prepare(d):
    origins=range(324,1728,24);cache={s:feature(d,s) for s in sorted(set(origins)|set(ALL))};aa={o:cache[o] for o in ALL};packs={}
    for o in ALL:
        rows=[]
        for i,s in enumerate(range(324,o,24)):
            # First two hours dense; rotate later sampling so all five-minute phases appear.
            h=np.unique(np.r_[np.arange(24),np.arange(24+i%12,289,12),288]);h=h[h<o-s]
            if not len(h):continue
            a=cache[s];t=s+h
            rows.append((d.values[t],a['b'][h],a['x'][h],a['threshold'][h],t,h))
        packs[o]=dict(zip(['y','b','x','threshold','t','lead'],[np.concatenate(v) for v in zip(*rows)]))
        assert packs[o]['t'].max()<o
    return aa,packs

def train_models(pack,take,cfg,folder):
    y=pack['y'][take];b=pack['b'][take];threshold=pack['threshold'][take];x=pack['x'][take];lead=pack['lead'][take]
    w=weights(pack['t'][take]).ravel();event=(y>threshold).ravel();models={}
    for j,(lo,hi) in enumerate(BANDS):
        rows=(lead>=lo)&(lead<hi);target=(y[rows]>threshold[rows]).ravel();ww=weights(pack['t'][take][rows]).ravel()
        assert target.any() and (~target).any()
        for mode in ['static','full']:models[f'prob_{mode}_b{j}']=train(matrix(x[rows],mode),target.astype(int),ww,cfg,'binary')
    flat=matrix(x,'full');target=((y-b)/1e6).ravel()
    for state,mask in [('normal',~event),('burst',event)]:
        assert mask.sum()>=100
        for label,q in [('q20',.2),('q50',.5),('q80',.8),('mean',None)]:
            models[state+'_'+label]=train(flat[mask],target[mask],w[mask],cfg,'regression' if q is None else 'quantile',q)
    folder.mkdir(parents=True,exist_ok=True)
    for name,model in models.items():(folder/(name+'.txt')).write_text(model.model_to_string(),encoding='utf-8')
    info=dict(prior=float(np.average(event,weights=w)),scales=two(y,b,w.reshape(y.shape)).tolist(),last_label=int(pack['t'][take].max()),
        training_events=int(event.size),burst_events=int(event.sum()),five_minute_phases=sorted(np.unique(pack['t'][take]%12).tolist()))
    write(folder/'fit.json',info);return models,info

def components(a,models,info,step):
    b=a['b'];threshold=a['threshold'];flat=matrix(a['x'],'full');result=dict(b=b,threshold=threshold,prior=np.array(info['prior']),scales=np.array(info['scales']))
    # Lead is a known feature, independent of labels; it also works for mixed-origin validation rows.
    lead=np.rint(a['x'][:,0,13]*288).astype(int)
    for mode in ['static','full']:
        p=np.empty_like(b)
        for j,(lo,hi) in enumerate(BANDS):
            rows=(lead>=lo)&(lead<hi)
            if rows.any():p[rows]=models[f'prob_{mode}_b{j}'].predict(matrix(a['x'][rows],mode),num_iteration=step,num_threads=4).reshape(-1,30)
        result['prob_'+mode]=np.clip(p,1e-5,1-1e-5)
    for state in ['normal','burst']:
        values=[]
        for label in ['q20','q50','q80','mean']:
            p=np.maximum(0,b+1e6*models[state+'_'+label].predict(flat,num_iteration=step,num_threads=4).reshape(b.shape))
            p=np.minimum(p,threshold) if state=='normal' else np.maximum(p,threshold);values.append(p)
        result[state+'_q']=np.maximum.accumulate(np.stack(values[:3]),axis=0);result[state+'_mean']=values[-1]
    return result

if __name__=='__main__':
    core.run(directory=OUT,configs=[dict(name='leaves7',leaves=7)],steps=[128],preparation=prepare,trainer=train_models,decoder=components)
    write(OUT/'sampling.json',dict(source=sha(__file__),reason='Original labels occupied only one phase of each 12-point hour',
        dense_leads=[0,23],rotating_later_stride=12,classifier_bands=BANDS,automatic_submission=False))
