"""Direct seasonal-residual boosting trained on raw rolling-origin public history."""
from round30_cpu import *

def feature(d,o):
    v=d.values[:o];base=seasonal(v,o);q=[];spread=[];last=[];local=[]
    for h in range(289):
        ix=np.arange(o+h-288,-1,-288);ix=ix[ix<o];samples=v[ix]
        q.append(samples.mean(0));spread.append(samples.std(0));last.append(samples[0])
        neighbors=(ix[:,None]+np.arange(-6,7)[None,:]).ravel();neighbors=neighbors[(neighbors>=0)&(neighbors<o)]
        local.append(v[neighbors].mean(0))
    tile=lambda z:np.broadcast_to(z,base.shape)
    columns=[np.log1p(z)/14 for z in [base,np.array(q),np.array(spread),np.array(last),np.array(local)]]
    for n in [12,72,288]:columns.extend([tile(np.log1p(v[-n:].mean(0))/14),tile(np.log1p(v[-n:].std(0))/14)])
    columns.extend([tile(d.clock[o:o+289,0,None]),tile(d.clock[o:o+289,1,None]),tile(np.arange(289)[:,None]/288),
        tile(np.log((v[-12:].mean(0)+1)/(v[-288:].mean(0)+1))),tile(np.arange(30))])
    return dict(b=base,x=np.stack(columns,-1).astype('float32'))

def training(d,o,cache):
    origins=range(288,o,24);rows=[]
    for s in origins:
        if s not in cache:cache[s]=feature(d,s)
        a=cache[s];h=np.arange(0,min(289,o-s),12);t=s+h
        rows.append((d.values[t],a['b'][h],a['x'][h],t))
    return dict(zip(['y','b','x','t'],[np.concatenate(v) for v in zip(*rows)]))

def run():
    d=Data();aa=load();cache={};configs=[dict(name=f'{loss}_l{leaves}',loss=loss,leaves=leaves) for loss,leaves in itertools.product(['mae','rmse','dual'],[7,31])];rows=[]
    prepared={};packs={}
    for o in ALL:
        packs[o]=training(d,o,cache);prepared[o]=feature(d,o)
    write(OUT/'direct/protocol.json',dict(configs=configs,source=sha(__file__),origins_step=24,horizon_stride=12,
        known_raw_features_only=True,steps=[64,256],mix=[.25,.5,1.],automatic_submission=False))
    for cfg in configs:
        folder=OUT/'direct'/cfg['name'];folder.mkdir(parents=True,exist_ok=True);ps={(step,amount):{} for step,amount in itertools.product([64,256],[.25,.5,1.])};records=[]
        for o in ALL:
            pack=packs[o];model=tree_fit(pack,np.ones(len(pack['t']),bool),cfg)
            (folder/f'model_{o}.txt').write_text(model.model_to_string(),encoding='utf-8')
            for step in [64,256]:
                p=tree_predict(prepared[o],model,step,1.)
                for amount in [.25,.5,1.]:ps[step,amount][o]=aa[o]['b']+amount*(p-aa[o]['b'])
            records.append(dict(origin=o,last_label=int(pack['t'].max()),training_events=int(pack['y'].size)))
        for (step,amount),preds in ps.items():
            dest=folder/f's{step}_a{amount}';dest.mkdir(exist_ok=True)
            for o,p in preds.items():np.save(dest/f'prediction_{o}.npy',p)
            row=dict(**cfg,step=step,amount=amount,records=records,folder=dest.relative_to(OUT).as_posix(),report=assess(d,aa,preds))
            write(dest/'result.json',row);rows.append(row);print('DIRECT30',cfg['name'],step,amount,row['report']['gains'],flush=True)
        write(OUT/'direct/screen.json',dict(rows=rows,complete=len(rows)==len(configs)*6))

if __name__=='__main__':run()
