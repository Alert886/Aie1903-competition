"""DEV-only mechanism replay and bounded fusion optimization for both portal tracks.

Legacy mechanisms are adapted to new series counts/zero rules; this is not an
assertion that every old hyperparameter combination or every full paper is rerun.
"""
import os,sys,argparse,time,itertools,functools
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from scipy.ndimage import gaussian_filter1d,median_filter,uniform_filter1d
from scipy.fft import dct,idct
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
from scipy.stats import rankdata
OUT=RUN/'fusion_routes';OLD=ROOT.parent/('portal_cell30_20261031' if (ROOT.parent/'portal_cell30_20261031').exists() else 'aie1903_cell30_20261031')

def load(path):
    a=np.load(path,allow_pickle=False).astype('float64');assert a.shape==(289,CELLS) and np.isfinite(a).all() and (a>=0).all(),path
    return a

def external(name,o):
    p=RUN/'external'/f'{name}_{o}.npy'
    if not p.exists() and TRACK=='cell30':p=OLD/'runs/external'/f'{name}_{o}.npy'
    return load(p)

def rawbase(o):return .5*(external('chronos',o)+external('timesfm',o))

def clockbase(values,o):
    if TRACK=='cell30':return load(OLD/'runs/predictions'/f'foundation_{o}.npy')
    errors={}
    for past in [288,576,864,1152]:
        if past>=o:continue
        q=rawbase(past)
        for h in range(min(289,o-past)):
            errors[past+h]=np.log1p(values[past+h])-np.log1p(q[h])
    correction=np.zeros(288)
    for slot in range(288):
        chunks=[v for t,v in errors.items() if t%288==slot]
        if chunks:correction[slot]=.5*np.median(np.concatenate(chunks))
    return np.maximum(np.expm1(np.log1p(rawbase(o))+correction[(o+np.arange(289))%288,None]),0)

def baseline(values,o):
    if TRACK=='cell30':return load(OLD/'followup/runs'/f'prediction_{o}.npy')
    return clockbase(values,o)

def mature_features(values,o,b):
    z=np.log1p(values[:o]);seas=np.log1p(seasonal(values,o));lead=np.broadcast_to((2*np.arange(289)/288-1)[:,None],b.shape)
    return np.stack([np.ones_like(b),np.tanh(np.log1p(b)-seas),np.tanh(np.log1p(b)-z[-288:].mean(0)),lead],-1)

def mature(values,o,b,arm):
    records={};used=[]
    for s in [288,576,720,864,1008,1152]:
        if s>=o:continue
        p=rawbase(s);x=mature_features(values[:s],s,p)
        for h in range(min(289,o-s)):
            t=s+h
            if t>=o-288:records[t]=(p[h],x[h],values[t],h)
        used.append(s)
    if not records:return b.copy(),dict(fallback=True)
    rows=[records[t] for t in sorted(records)];bb=np.array([r[0] for r in rows]);xx=np.array([r[1] for r in rows]);y=np.array([r[2] for r in rows]);support=np.unique([r[3] for r in rows])
    if arm=='intercept':xx=xx[...,:1]
    if arm=='threshold':
        xx=loadgates(bb)
    # Bounded regularized relative residual regression. Matches visible-event
    # features and support guard; explicitly not legacy five-loss SLSQP objective.
    target=np.clip((y-bb)/(bb+THRESHOLDS[0]*.01),-.5,.5)
    xf=xx.reshape(-1,xx.shape[-1]);yf=target.ravel()
    beta=np.linalg.solve(xf.T@xf+len(xf)*np.eye(xf.shape[1]),xf.T@yf)
    beta*=min(1.,.03/max(abs(beta).sum(),1e-12))
    feat=mature_features(values[:o],o,b)
    if arm=='intercept':feat=feat[...,:1]
    if arm=='threshold':feat=loadgates(b)
    change=feat@beta
    if arm!='unguarded':change[~np.isin(np.arange(289),support)]=0
    return b*(1+change),dict(sources=used,beta=beta.tolist(),unique_times=len(rows),observed_leads=support.tolist(),last_target=max(records),estimator='ridge_l1bounded',last_target_exclusive=o)

def loadgates(b):
    s=[1/(1+(t/np.maximum(b,1e-12))**4) for t in THRESHOLDS]
    return np.stack([1-s[0],s[0]-s[1],s[1]],-1)

def regimes(values,o,b,members):
    z=np.log1p(values[:o]);level=(z[-36:]-z[-324:-288]).mean(0)
    vol=np.log((np.diff(z[-72:],axis=0).std(0)+.05)/(np.diff(z[-360:-72],axis=0).std(0)+.05))
    a=z[-144:]-z[-144:].mean(0);c=z[-432:-288]-z[-432:-288].mean(0)
    per=(a*c).sum(0)/np.maximum(np.sqrt((a*a).sum(0)*(c*c).sum(0)),1e-8)
    dis=np.std(np.array([np.log1p(p) for p in members]),axis=0)
    sig=lambda x:1/(1+np.exp(-np.clip(x,-30,30)))
    return {'level':np.broadcast_to(sig(level/.35),b.shape),'volatility':np.broadcast_to(sig(vol/.7),b.shape),
            'periodicity':np.broadcast_to((np.clip(per,-1,1)+1)/2,b.shape),'disagreement':sig((dis-.15)/.15),
            'load':b/(b+THRESHOLDS[1]),'lowload':THRESHOLDS[0]/(b+THRESHOLDS[0]),
            'horizon':np.broadcast_to(np.arange(289)[:,None]/288,b.shape)}

def ecdf(history,b,mode):
    # Exact legacy raw-scale midrank mapping, with zero-safe denominators.
    med=np.median(b,axis=0);constant=np.ptp(b,axis=0)<=1e-12*np.maximum(b.max(0),1)
    if mode=='iqr':
        hg=np.quantile(history,[.25,.75],axis=0);bg=np.quantile(b,[.25,.75],axis=0)
        ratio=(hg[1]-hg[0])/np.maximum(bg[1]-bg[0],1e-30);out=np.maximum(med+(b-med)*ratio,0)
    else:
        rank=(rankdata(b,method='average',axis=0)-1)/(len(b)-1)
        out=np.stack([np.quantile(history[:,c],rank[:,c]) for c in range(b.shape[1])],axis=1)
        if mode=='anchored':out*=med/np.maximum(np.median(out,axis=0),1e-30)
    out=np.maximum(out,0);out[:,constant]=b[:,constant];return out

def mature_bank(values,o):
    bs=[];xs=[];ys=[];times=[];leads=[]
    for s in [288,576,720,864,1008,1152]:
        if s>=o:continue
        p=rawbase(s);feat=mature_features(values[:s],s,p)
        ts=np.arange(max(s,o-288),min(s+289,o));hs=ts-s
        if not len(ts):continue
        bs.append(p[hs]);xs.append(feat[hs]);ys.append(values[ts]);times.extend(ts);leads.extend(hs)
    t=np.array(times);unique,ix,count=np.unique(t,return_inverse=True,return_counts=True)
    weights=np.broadcast_to((1/count[ix])[:,None],(len(t),CELLS)).copy();weights/=weights.sum()
    return np.concatenate(bs),np.concatenate(xs),np.concatenate(ys),weights,np.unique(leads),unique

def mature_canonical(values,o,b,arm):
    bb,xx,y,w,leads,t=mature_bank(values[:o],o)
    if arm=='intercept':xx=xx[...,:1]
    k=xx.shape[-1];obj=Objective([y],[bb],[(bb[...,None]*xx)],rowweights=[w])
    def fun(z):
        beta=z[:k]-z[k:];r,g=obj.calculate(beta);value=r.mean()+(beta*beta).sum();grad=g.mean((0,1))+2*beta
        return value,np.r_[grad,-grad]
    opt=minimize(fun,np.zeros(2*k),jac=True,method='SLSQP',bounds=[(0,.03)]*(2*k),constraints=[dict(type='ineq',fun=lambda z:.03-z.sum(),jac=lambda z:-np.ones(2*k))],options=dict(maxiter=250,ftol=1e-11))
    beta=opt.x[:k]-opt.x[k:];assert np.isfinite(beta).all() and abs(beta).sum()<=.03000001
    feat=mature_features(values[:o],o,b)[...,:k];change=feat@beta;change[~np.isin(np.arange(289),leads)]=0
    return b*(1+change),dict(beta=beta.tolist(),optimizer_success=bool(opt.success),objective=fun(opt.x)[0],unique_times=len(t),last_target=int(t[-1]),observed_leads=leads.tolist(),inverse_multiplicity=True)

def online(values,o,b):
    records={}
    for s in [288,576,720,864,1008,1152]:
        if s>=o:continue
        p=rawbase(s)
        for h in range(min(289,o-s)):records[s+h]=np.clip(np.log1p(values[s+h])-np.log1p(p[h]),-1,1)
    ts=sorted(records);e=np.array([records[t] for t in ts]);long=e[-288:].mean(0);ans={}
    for family,window,decay in itertools.product(['global','cell','dual'],[36,144],[36,144,0]):
        n=min(len(e),window);w=np.exp(-np.arange(n-1,-1,-1)/max(1,n/3));w/=w.sum()
        cell=w@e[-n:]-long;global_=np.full(CELLS,np.median(cell));signals={'global':global_,'cell':cell,'dual':cell-global_}
        fade=np.exp(-np.arange(289)/decay) if decay else np.ones(289)
        ans[f'online_{family}_w{window}_d{decay}']=(b+1)*np.expm1(np.clip(signals[family],-.35,.35)*fade[:,None])
    for width,decay in itertools.product([13,37],[36,144,0]):
        # Absolute clock alignment even when an early prefix has fewer than288 residuals.
        phase=np.zeros((288,CELLS));counts=np.zeros(288)
        for t,err in zip(ts[-288:],e[-288:]):phase[t%288]+=err;counts[t%288]+=1
        phase/=np.maximum(counts[:,None],1);phase=uniform_filter1d(phase,width,axis=0,mode='wrap')
        signal=phase[(o+np.arange(289))%288]-long;fade=np.exp(-np.arange(289)/decay) if decay else np.ones(289)
        ans[f'online_season_w{width}_d{decay}']=(b+1)*np.expm1(np.clip(signal,-.35,.35)*fade[:,None])
    return ans

def phase(values,o,b):
    z=np.log1p(values[:o]);recent=.5*(z[-288:]+z[-576:-288]);forecast=np.log1p(b[:288]);inner=np.arange(6,282);shifts=np.arange(-6,7)
    losses=np.array([((forecast[inner]-recent[inner-s])**2).sum(0) for s in shifts]);correction=-shifts[losses.argmin(0)]
    ix=np.clip(np.arange(289)[:,None]-correction[None],0,288)
    return np.take_along_axis(b,ix,axis=0)

def gp_seasonal(values,o,b,method):
    z=np.log1p(values[:o]);delta=z[-288:]-z[-576:-288]
    scale=np.maximum(1.4826*np.median(abs(delta-np.median(delta,axis=0)),axis=0),.1)
    e=np.clip(z[-48:]-z[-336:-288],-np.log(3),np.log(3))/scale
    if method in ['bias','ema']:
        weights=np.ones(48) if method=='bias' else .95**np.arange(47,-1,-1)
        mu=np.exp(-(np.arange(289)+1)[:,None]/144)*np.average(e*scale,axis=0,weights=weights)
    else:
        if method=='shuffled':e=e[np.random.default_rng(42).permutation(48)]
        t=np.arange(48);gap=abs(t[:,None]-t[None]);kernels=np.array([np.exp(-gap/12),np.exp(-gap/144),np.eye(48)])
        cov=e@e.T/e.shape[1];initial=np.log([.3,.3,.4])
        def obj(x):
            weights=np.exp(x);k=np.einsum('i,ijk->jk',weights,kernels)+np.eye(48)*1e-8;cf=cho_factor(k,lower=True);inv=cho_solve(cf,np.eye(48))
            v=np.log(np.diag(cf[0])).sum()+.5*np.sum(inv*cov)+.001*np.sum((x-initial)**2)
            g=.5*np.einsum('jk,ijk->i',inv-inv@cov@inv,kernels)*weights+.002*(x-initial)
            return v,g
        x=initial if method=='fixed' else minimize(obj,initial,jac=True,method='L-BFGS-B',bounds=[(-6,3)]*3).x
        weights=np.exp(x);k=np.einsum('i,ijk->jk',weights,kernels)+np.eye(48)*1e-8;fg=48+np.arange(289)[:,None]-t[None]
        mu=(weights[0]*np.exp(-fg/12)+weights[1]*np.exp(-fg/144))@cho_solve(cho_factor(k,lower=True),e)*scale
    return b*np.exp(np.clip(mu,-np.log(1.5),np.log(1.5)))

def available_members(o):
    members={'chronos':external('chronos',o),'timesfm':external('timesfm',o),'foundation_raw':rawbase(o)}
    for f in sorted((OUT/'cpu').glob(f'*/{o}.npy')):members['cpu_'+f.parent.name]=load(f)
    for f in sorted((RUN/'scratch').glob(f'*/s42/{o}/prediction*.npy')):
        members['scratch_'+f.parents[2].name+'_'+f.stem.replace('prediction','')]=load(f)
    for f in sorted((RUN/'pure_routes').glob(f'*/s42/{o}/prediction*.npy')):
        members['pure_'+f.parents[2].name+'_'+f.stem.replace('prediction','')]=load(f)
    # Add future expert adapters via an explicit common array manifest, never arbitrary recursive files.
    manifest=OUT/'extra_members.json'
    if manifest.exists():
        for name,paths in read(manifest).items():
            if str(o) in paths:members[name]=load(ROOT/paths[str(o)])
    return members

def build(o):
    d=Data();b=baseline(d.values,o);members=available_members(o);directions={};meta={}
    clipped=lambda q:np.clip(q-b,-.5*b,.5*b)
    for name,q in members.items():directions['member_'+name]=clipped(q)
    for name,filterer in [('gaussian3',lambda z:gaussian_filter1d(z,3,axis=0)),('median13',lambda z:median_filter(z,size=(13,1))),('smooth13',lambda z:uniform_filter1d(z,13,axis=0))]:
        directions[name]=clipped(np.expm1(filterer(np.log1p(b))))
    spectrum=dct(np.log1p(b),axis=0,norm='ortho')
    for k in [8,24,72]:
        a=spectrum.copy();a[k:]=0;directions[f'frequency{k}']=clipped(np.expm1(np.maximum(idct(a,axis=0,norm='ortho'),0)))
    for history,mode in itertools.product([288,576],['absolute','anchored','iqr']):directions[f'ecdf_{mode}_{history}']=clipped(ecdf(d.values[o-history:o],b,mode))
    directions['phase']=clipped(phase(d.values,o,b))
    z=np.log1p(d.values[:o]);recent=(z[-24:]-z[-312:-288]).mean(0)
    directions['level_shock']=clipped(b*np.exp(recent[None]*np.exp(-np.arange(289)[:,None]/72)))
    ratio=np.clip(z[-288:].std(0)/np.maximum(np.log1p(b).std(0),.1),.7,1.3)
    directions['amplitude']=clipped(np.expm1(np.maximum(np.log1p(b).mean(0)+(np.log1p(b)-np.log1p(b).mean(0))*ratio,0)))
    for arm in ['conditional','intercept','threshold','unguarded']:
        p,m=mature(d.values,o,b,arm);directions['matured_'+arm]=clipped(p);meta[arm]=m
    for arm in ['conditional','intercept']:
        p,m=mature_canonical(d.values,o,b,arm);directions['canonical_'+arm]=clipped(p);meta['canonical_'+arm]=m
    directions.update({n:np.clip(a,-.5*b,.5*b) for n,a in online(d.values[:o],o,b).items()})
    for method in ['fitted','fixed','bias','ema','shuffled']:directions['gp_seasonal_'+method]=clipped(gp_seasonal(d.values,o,b,method))
    # Historical correlation eigenspace, never a geographically invented graph.
    hist=z[-288:];hist=(hist-hist.mean(0))/np.maximum(hist.std(0),.1);_,vec=np.linalg.eigh(hist.T@hist/len(hist))
    primary=members.get('scratch_normal_short_250',members['chronos'])
    for rank in [2,8]:
        v=vec[:,-min(rank,CELLS):];delta=np.log1p(primary)-np.log1p(b)
        directions[f'lowrank{rank}']=clipped(np.expm1(np.maximum(np.log1p(b)+delta@v@v.T,0)))
    directions['member_difference']=np.clip(members['chronos']-members['timesfm'],-.5*b,.5*b)
    gate=regimes(d.values,o,b,[members['chronos'],members['timesfm'],primary])
    for name,w in gate.items():directions['gated_'+name]=clipped(primary)*w
    for i in range(3):
        mask=np.zeros((289,1));mask[i*96:289 if i==2 else (i+1)*96]=1
        directions[f'horizon_block{i}']=clipped(primary)*mask
    lg=loadgates(b)
    for k in range(3):directions[f'calibration_load{k}']=b*lg[...,k]
    for mode in ['absolute','anchored']:
        delta=clipped(ecdf(d.values[o-288:o],b,mode))
        for k in range(3):directions[f'loadshape_{mode}_{k}']=delta*lg[...,k]
    change=np.clip(z[-288:]-z[-576:-288],-np.log(3),np.log(3))
    for structure in ['cell','block']:
        if structure=='cell':v=np.broadcast_to(np.minimum(.5*change.var(0),1),(289,CELLS))
        else:
            slots=((np.arange(o-288,o)%288)*6)//288;v6=np.array([np.minimum(.5*change[slots==k].var(0),1) for k in range(6)])
            v=v6[(((o+np.arange(289))%288)*6)//288]
        for kappa in [.5,1.,2.]:directions[f'volatility_decision_{structure}_{kappa}']=clipped(b*np.exp(np.clip(-kappa*(v-v.mean(1,keepdims=True)),-np.log(1.5),np.log(1.5))))
    for k in ['level','volatility','periodicity','disagreement']:directions['calibration_'+k]=b*(2*gate[k]-1)
    directions['calibration_global']=b
    for name,a in directions.items():
        assert a.shape==b.shape and np.isfinite(a).all(),name
        target=OUT/'directions'/name/f'{o}.npy';target.parent.mkdir(parents=True,exist_ok=True);np.save(target,a)
    p=OUT/'reference'/f'{o}.npy';p.parent.mkdir(parents=True,exist_ok=True);np.save(p,b)
    write(OUT/'build'/f'{o}.json',dict(origin=o,data=d.fingerprint,members=list(members),directions=list(directions),matured=meta,source=sha(__file__)))
    print('DIRECTIONS',TRACK,o,len(directions),flush=True)

class Objective:
    """Exact official pooled errors, analytic gradients, zero-safe MAPE masks."""
    def __init__(self,ys,bs,ds,rowweights=None):
        self.y=np.array([a.ravel() for a in ys]);self.b=np.array([a.ravel() for a in bs]);self.d=np.array([a.reshape(-1,a.shape[-1]) for a in ds]);self.k=self.d.shape[-1]
        self.weights=np.zeros((len(ys),4,self.y.shape[1]));self.weights[:,0]=1/self.y.shape[1] if rowweights is None else np.array([w.ravel()/w.sum() for w in rowweights])
        for i,y in enumerate(self.y):
            for j,t in enumerate([0,*THRESHOLDS]):
                m=y>0 if j==0 else y>=t
                w=self.weights[i,0];self.weights[i,j+1,m]=100/y[m]*w[m]/max(w[m].sum(),1e-30)
        self.ref=self.calculate(np.zeros(self.k),normalize=False)[0]
    def calculate(self,x,normalize=True):
        e=self.b+np.einsum('fnk,k->fn',self.d,x)-self.y
        a=np.einsum('fmn,fn->fm',self.weights,abs(e));aj=np.einsum('fmn,fn,fnk->fmk',self.weights,np.sign(e),self.d)
        r=np.sqrt((e*e*self.weights[:,0]).sum(1));rj=np.einsum('fn,fn,fnk->fk',self.weights[:,0],e,self.d)/np.maximum(r[:,None],1e-12)
        values=np.c_[a[:,0],r,a[:,1:]];jac=np.concatenate([aj[:,:1],rj[:,None],aj[:,1:]],axis=1)
        if normalize:values=values/np.maximum(self.ref,1e-12);jac=jac/np.maximum(self.ref[...,None],1e-12)
        return values,jac

def fit(name,names,bounds,protected=None,penalty=.001):
    d=Data();bs=[load(OUT/'reference'/f'{o}.npy') for o in DEV]
    ds=[np.stack([np.load(OUT/'directions'/n/f'{o}.npy') for n in names],-1) for o in DEV]
    ys=[d.values[o:o+289] for o in DEV];objective=Objective(ys,bs,ds)
    protected=list(range(5)) if protected is None else protected
    def fun(x):
        r,g=objective.calculate(x);return r.mean()+penalty*(x*x).sum(),g.mean((0,1))+2*penalty*x
    def con(x):
        r,g=objective.calculate(x);return np.r_[1-r.mean(0)[protected],(1.02-r).ravel()],np.concatenate([-g.mean(0)[protected],-g.reshape(-1,len(names))])
    opt=minimize(fun,np.zeros(len(names)),jac=True,method='SLSQP',bounds=bounds,
                 constraints=[dict(type='ineq',fun=lambda x:con(x)[0],jac=lambda x:con(x)[1])],options=dict(maxiter=150,ftol=1e-10))
    predictions=[b+np.einsum('hck,k->hc',a,opt.x) for b,a in zip(bs,ds)]
    assert all(np.isfinite(p).all() and (p>=-1e-8).all() for p in predictions)
    predictions=[np.maximum(p,0) for p in predictions]
    report=compare([metrics(y,p) for y,p in zip(ys,predictions)],[metrics(y,b) for y,b in zip(ys,bs)])
    row=dict(name=name,names=names,coefficients=opt.x.tolist(),bounds=bounds,protected=protected,solver_success=bool(opt.success),solver_message=str(opt.message),min_constraint=float(con(opt.x)[0].min()),**report)
    row['qualifies_dev']=qualifies(row,3) and row['min_constraint']>=-1e-7
    if row['qualifies_dev']:
        for o,p in zip(DEV,predictions):
            path=OUT/'fitted'/name/f'{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
    return row

def check_objective():
    rng=np.random.default_rng(42);y=np.exp(rng.normal(11,3,(2,30,10)));y[0,:5]=0;b=y*.9+20;ds=rng.normal(size=(2,30,10,3))*100
    obj=Objective(y,b,ds);x=np.array([.03,-.02,.01]);r,j=obj.calculate(x)
    numeric=np.stack([(obj.calculate(x+np.eye(3)[k]*1e-5)[0]-obj.calculate(x-np.eye(3)[k]*1e-5)[0])/2e-5 for k in range(3)],-1)
    np.testing.assert_allclose(j,numeric,rtol=1e-5,atol=1e-6)
    for i in range(2):np.testing.assert_allclose(r[i],[metrics(y[i],b[i]+ds[i]@x)[k]/metrics(y[i],b[i])[k] for k in KEYS],rtol=1e-12)

def search(stage='single'):
    check_objective();rows=[];outpath=OUT/f'{stage}_search.json'
    existing={r['name']:r for r in read(outpath)} if outpath.exists() else {}
    names=sorted(p.name for p in (OUT/'directions').iterdir() if all((p/f'{o}.npy').exists() for o in DEV))
    tasks=[]
    if stage=='single':
        for n in names:
            if n.startswith('calibration_'):tasks.append((n,[n],[(-.005,.005)],None));continue
            tasks.append((n,[n,'calibration_global'],[(-.3,.5) if n=='member_difference' else (0,.5),(-.005,.005)],None))
    else:
        source=read(OUT/'single_search.json');rank=sorted(source,key=lambda r:(r['metric_wins']!=5,-r['gain_percent']))
        winners=[r for r in rank if r['qualifies_dev']][:8]
        for r in rank[:12]:
            for ex in range(5):tasks.append((r['name']+f'_exclude{ex}',r['names'],r['bounds'],[k for k in range(5) if k!=ex]))
        if winners:
            selected=list(dict.fromkeys(n for r in winners for n in r['names'] if n!='calibration_global'))[:6]
            tasks.append(('joint_nonnegative',selected+['calibration_global'],[(0,.15)]*len(selected)+[(-.005,.005)],None))
            for group in [['calibration_load0','calibration_load1','calibration_load2'],['calibration_level','calibration_volatility','calibration_periodicity','calibration_disagreement']]:
                tasks.append(('joint_'+group[0],selected[:4]+group,[(0,.2)]*len(selected[:4])+[(-.005,.005)]*len(group),None))
        tasks += [('gated_joint',[f'gated_{k}' for k in ['level','volatility','periodicity','disagreement','load']]+['calibration_global'],[(0,.15)]*5+[(-.005,.005)],None),
                  ('horizon_joint',[f'horizon_block{k}' for k in range(3)]+['calibration_global'],[(0,.5)]*3+[(-.005,.005)],None)]
    for name,nn,bounds,prot in tasks:
        if name in existing:rows.append(existing[name]);continue
        start=time.time();row=fit(name,nn,bounds,prot);row['seconds']=time.time()-start;rows.append(row);write(outpath,rows)
        print('FUSION_DEV',TRACK,name,round(row['gain_percent'],5),row['metric_wins'],row['fold_wins'],row['qualifies_dev'],flush=True)
    write(outpath,rows)
    qualified=sorted([r for r in rows if r['qualifies_dev']],key=lambda r:(r['metric_wins']!=5,-r['gain_percent']))
    write(OUT/f'{stage}_shortlist.json',dict(stage=stage,selected=qualified[:4],warning='DEV selection only. No CHECK/1439 scoring performed.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['build','single','joint','check']);a=p.parse_args()
    if a.mode=='build':
        for o in DEV:build(o)
    elif a.mode=='check':check_objective();print('OBJECTIVE_CHECK_PASSED')
    else:search(a.mode)
