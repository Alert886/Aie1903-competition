"""New Cell30 directions: robust periodic regression, trajectory analogs, rank calibration."""
from round30_cpu import *
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from scipy.ndimage import uniform_filter1d
import argparse

OUT=ROOT.parent/'round31_cell30_20261103'

def harmonic_design(t,origin,k):
    phase=np.asarray(t)*2*np.pi/288
    # Trend is damped beyond the forecast origin, preventing unlimited extrapolation.
    trend=(np.asarray(t)-origin)/288
    trend=np.where(trend>0,1-np.exp(-trend),trend)
    return np.column_stack([np.ones(len(t)),trend]+[fun(j*phase) for j in range(1,k+1) for fun in [np.sin,np.cos]])

def periodic(d,o,cfg):
    y=d.values[:o];scale=np.maximum(np.median(y,axis=0),1);z=y/scale
    x=harmonic_design(np.arange(o),o,cfg['harmonics']);future=harmonic_design(np.arange(o,o+289),o,cfg['harmonics'])
    tw=np.exp2((np.arange(o)-(o-1))/cfg['half_life']);tw/=tw.sum();dim=x.shape[1]
    reg=np.eye(dim)*.01;reg[0,0]=1e-6;reg[1,1]=.1
    coef=np.linalg.solve(x.T@(tw[:,None]*x)+reg,x.T@(tw[:,None]*z))
    if cfg['loss']=='lad':
        for _ in range(30):
            error=x@coef-z;w=tw[:,None]/np.sqrt(error*error+.03**2)
            lhs=np.einsum('tc,ti,tj->cij',w,x,x)+reg[None]
            rhs=np.einsum('tc,tc,ti->ci',w,z,x)
            new=np.linalg.solve(lhs,rhs[...,None])[...,0].T
            if abs(new-coef).max()<1e-7:coef=new;break
            coef=new
    p=np.maximum(0,(future@coef)*scale)
    return p,dict(coefficients=coef.tolist(),scale=scale.tolist(),last_label=o-1)

def analog(d,o,cfg):
    lookback=cfg['lookback'];last=o-289
    origins=np.arange(lookback,last+1,12)
    if not len(origins):return seasonal(d.values,o),dict(fallback=True,last_label=o-1)
    raw=d.values[:o];samples=[];labels=[];groups=[];phases=[];locations=[]
    def representation(hist):
        log=np.log1p(hist);loc=np.mean(log,axis=0);sd=np.std(log,axis=0).clip(.15)
        bins=log.reshape(12,lookback//12,30).mean(1)
        rep=((bins-loc)/sd).T
        return rep,loc,sd
    for s in origins:
        rep,loc,sd=representation(raw[s-lookback:s])
        samples.append(rep);labels.append(np.log1p(raw[s:s+289]).T-loc[:,None]);locations.append(loc)
        groups.extend([(int(s//288),c) for c in range(30)]);phases.extend([s%288]*30)
    x=np.concatenate(samples);future=np.concatenate(labels);phase=np.array(phases);groups=np.array(groups)
    query,qloc,qsd=representation(raw[o-lookback:o]);dist=cdist(query,x,'sqeuclidean')/12
    clock=abs(phase-o%288);clock=np.minimum(clock,288-clock)
    dist+=4*(clock/72)**2
    # Prefer similar amplitude variation; it is measured only in input windows.
    historical_sd=np.concatenate([representation(raw[s-lookback:s])[2] for s in origins])
    dist+=(np.log(qsd[:,None]/historical_sd[None,:]))**2*.25
    pred=np.empty((289,30));selection=[]
    for c in range(30):
        ids=[];used=set()
        for idx in np.argsort(dist[c],kind='stable'):
            group=tuple(groups[idx])
            if group in used:continue
            ids.append(int(idx));used.add(group)
            if len(ids)>=cfg['neighbors']:break
        ids=np.array(ids);dd=dist[c,ids];w=np.exp(-(dd-dd.min())/max(float(np.median(dd)),.1));w/=w.sum()
        candidates=np.expm1(np.clip(future[ids]+qloc[c],0,23))
        if cfg['loss']=='mean':pred[:,c]=w@candidates
        else:
            order=np.argsort(candidates,axis=0,kind='stable');values=np.take_along_axis(candidates,order,axis=0)
            ordered_weights=np.take_along_axis(np.broadcast_to(w[:,None],candidates.shape),order,axis=0)
            ix=(ordered_weights.cumsum(0)<.5).sum(0).clip(0,len(ids)-1);pred[:,c]=values[ix,np.arange(289)]
        selection.append(dict(indices=ids.tolist(),weights=w.tolist()))
    return pred,dict(last_label=int(origins[-1]+288),origins=origins.tolist(),selections=selection)

def weighted_median(v,w):
    ix=np.argsort(v,kind='stable');v=v[ix];w=w[ix];return float(v[np.searchsorted(np.cumsum(w),.5*w.sum())])

def rank_correct(d,aa,o,cfg):
    pack=mature(d,aa,o)
    if pack is None:return aa[o]['b'].copy(),dict(fallback=True)
    y=pack['y'];b=pack['b'];times=pack['t'];w=weights(times)*np.exp2((times-o)/cfg['half_life'])[:,None]
    # Fixed forecast-level cutpoints; no binning by unseen true flow.
    knots=np.array([0,3e5,6e5,1e6,1.5e6,2.5e6,np.inf]);bins=np.digitize(b,knots[1:-1]);predbins=np.digitize(aa[o]['b'],knots[1:-1])
    residual=y-b;deltas=np.zeros((30,len(knots)-1));records=[]
    for group in range(len(knots)-1):
        mask=bins==group
        if mask.any():
            global_delta=weighted_median(residual[mask],w[mask]);global_mean=float(np.average(residual[mask],weights=w[mask]));global_delta=(1-cfg['mean_mix'])*global_delta+cfg['mean_mix']*global_mean
        else:global_delta=0.
        for c in range(30):
            m=mask[:,c]
            if m.any():
                # Shrink by the count of unique timestamps, not duplicated forecast events.
                n=len(np.unique(times[m]));local=weighted_median(residual[m,c],w[m,c]);localmean=float(np.average(residual[m,c],weights=w[m,c]))
                local=(1-cfg['mean_mix'])*local+cfg['mean_mix']*localmean;strength=n/(n+cfg['prior'])
            else:n=0;local=0.;strength=0.
            deltas[c,group]=strength*local+(1-strength)*global_delta
    bnew=aa[o]['b'];correction=deltas[np.arange(30)[None,:],predbins]
    # A broad bound allows real changes without negative predictions or tiny-value explosions.
    correction=np.clip(correction,-.5*np.maximum(bnew,1),.5*np.maximum(bnew,1))
    return np.maximum(0,bnew+correction),dict(last_label=int(times.max()),deltas=deltas.tolist(),knots=knots[:-1].tolist())

def run(branch):
    d=Data();aa=load();rows=[]
    if branch=='periodic':
        configs=[dict(name=f'k{k}_{loss}_h{half}',harmonics=k,loss=loss,half_life=half) for k,loss,half in itertools.product([4,8],['lad','mean'],[288,864])];method=lambda o,c:periodic(d,o,c)
    elif branch=='analog':
        configs=[dict(name=f'ctx{ctx}_n{n}_{loss}',lookback=ctx,neighbors=n,loss=loss) for ctx,n,loss in itertools.product([72,144],[8,32],['median','mean'])];method=lambda o,c:analog(d,o,c)
    else:
        configs=[dict(name=f'prior{prior}_h{half}_mean{mix}',prior=prior,half_life=half,mean_mix=mix) for prior,half,mix in itertools.product([288,1152],[288,864],[0.,.25])];method=lambda o,c:rank_correct(d,aa,o,c)
    write(OUT/branch/'protocol.json',dict(configs=configs,amounts=[.25,.5,1.],source=sha(__file__),seed=42,automatic_submission=False))
    for cfg in configs:
        folder=OUT/branch/cfg['name'];folder.mkdir(parents=True,exist_ok=True);raw={};records=[]
        for o in ALL:
            p,record=method(o,cfg);assert p.shape==(289,30) and np.isfinite(p).all() and p.min()>=0
            assert record.get('last_label',o-1)<o;np.save(folder/f'raw_{o}.npy',p);write(folder/f'model_{o}.json',record)
            raw[o]=p;records.append(dict(origin=o,**record))
        for amount in [.25,.5,1.]:
            ps={o:aa[o]['b']+amount*(raw[o]-aa[o]['b']) for o in ALL};dest=folder/f'a{amount}';dest.mkdir(exist_ok=True)
            for o,p in ps.items():np.save(dest/f'prediction_{o}.npy',p)
            row=dict(**cfg,amount=amount,folder=dest.relative_to(OUT).as_posix(),report=assess(d,aa,ps));write(dest/'result.json',row);rows.append(row)
            print('ROUND31',branch,cfg['name'],amount,row['report']['gains'],flush=True)
        write(OUT/branch/'screen.json',dict(rows=rows,complete=len(rows)==len(configs)*3))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('branch',choices=['periodic','analog','rank']);args=parser.parse_args();run(args.branch)
