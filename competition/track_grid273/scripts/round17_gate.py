"""Convex loss-specific experts, followed by causal joint specialist gates."""
from round17_specialists import *
from scipy.optimize import minimize

def groups(b,mode):
    if mode=='fixed':return np.ones((*b.shape,1))
    low=1/(1+(b/1e4)**2);high=1-1/(1+(b/1e5)**2)
    # Nonnegative partition, unlike low+high overlap subtraction.
    return np.stack([low,(1-low)*(1-high),(1-low)*high],-1)

def candidates(o,task,neural=False,scaled=False,tail=False):
    a=load(o);p=[a['b']];names=['round16']
    p.extend(a['p'][...,i] for i in range(1,a['p'].shape[-1]));names.extend(f'legacy_{i}' for i in range(1,a['p'].shape[-1]))
    p.extend(a['q'][j] for j in [2,4,6,8]);names.extend(f'toto_q{j+1}' for j in [2,4,6,8])
    p.append(a['m']);names.append('old_mape_lstm')
    if task=='mape':p.append(a['m_best']);names.append('round10_mape_best')
    for radius in [36,144]:
        p.append(np.load(OUT/'empirical'/f'{task}_r{radius}'/f'prediction_{o}.npy'));names.append(f'empirical_{radius}')
    if neural:
        p.append(np.load(OUT/'lstm'/task/'s42_steps600'/f'prediction_{o}.npy'));names.append('lstm_single')
    if task=='mape':
        anchor=names.index('round10_mape_best');p[0],p[anchor]=p[anchor],p[0];names[0],names[anchor]=names[anchor],names[0]
    if scaled:
        p.extend([.8*p[0],1.2*p[0]]);names.extend(['anchor_scale0.8','anchor_scale1.2'])
    if tail:
        median=a['q'][4];sigma=((np.log1p(a['q'][8])-np.log1p(a['q'][0]))/2.5631031311).clip(.05,2.)
        for temperature in [.5,1.]:
            mean=np.expm1(np.log1p(median)+.5*(temperature*sigma)**2)
            p.append(np.minimum(mean,np.maximum(3*a['b'],a['q'][8])));names.append(f'toto_mean_approx_{temperature}')
    return np.maximum(np.stack(p,-1),FLOORS[task]),names

def mature(d,aa,zz,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);t=np.arange(s,s+n);take=(t>=o-1152)&(t%3==0)
        if take.any():rows.append((d.values[s:s+n][take],aa[s][:n][take],zz[s][:n][take],t[take]))
    return None if not rows else dict(zip(['y','p','g','times'],[np.concatenate(v) for v in zip(*rows)]))

def fit(pack,task,penalty=.001):
    y,p,g,t=[pack[k] for k in ['y','p','g','times']]
    _,ix,count=np.unique(t,return_inverse=True,return_counts=True)
    w=np.broadcast_to((1/count[ix])[:,None],y.shape);G=g.shape[-1];E=p.shape[-1]
    basis=(g[...,None]*p[...,None,:]).reshape(*y.shape,G*E)
    masks=[y>0,y>=1e4,y>=1e5]
    mw=[w*m/np.maximum(y,1)*100/max((w*m).sum(),1) for m in masks]
    den=w.sum();start=np.zeros((G,E));start[:,0]=1.;start=start.ravel()
    def scores(beta):
        pred=np.einsum('tck,k->tc',basis,beta);error=pred-y;absolute=abs(error);sign=np.sign(error)
        rmse=np.sqrt((w*error**2).sum()/den)
        v=np.array([(w*absolute).sum()/den,rmse,*[(a*absolute).sum() for a in mw]])
        j=np.stack([np.einsum('tc,tck->k',w*sign,basis)/den,
                    np.einsum('tc,tck->k',w*error,basis)/den/max(rmse,1e-12),
                    *[np.einsum('tc,tck->k',a*sign,basis) for a in mw]])
        return v,j
    ref=scores(start)[0].clip(1e-12);target=TASKS.index(task) if task!='joint' else None
    def objective(beta):
        v,j=scores(beta);v=v/ref;j=j/ref[:,None]
        if task=='joint':
            violation=np.maximum(v-1,0);val=v.mean()+5*violation.sum();grad=j.mean(0)+5*j[v>1].sum(0)
        else:val=v[target];grad=j[target]
        delta=beta-start
        return val+penalty*np.dot(delta,delta),grad+2*penalty*delta
    matrix=np.kron(np.eye(G),np.ones((1,E)))
    result=minimize(objective,start,jac=True,method='SLSQP',bounds=[(0,1)]*len(start),
                    constraints=[dict(type='eq',fun=lambda x:matrix@x-1,jac=lambda x:matrix)],
                    options=dict(maxiter=100,ftol=1e-8))
    feasible=np.isfinite(result.x).all() and result.x.min()>=-1e-7 and np.max(abs(matrix@result.x-1))<1e-6
    accepted=bool(feasible and objective(result.x)[0]<objective(start)[0]-1e-8)
    beta=result.x if accepted else start
    beta=beta.reshape(G,E).clip(0);beta/=beta.sum(-1,keepdims=True)
    return beta,dict(weights=beta.tolist(),accepted=accepted,solver_success=bool(result.success),message=str(result.message),
                    objective=float(objective(beta.ravel())[0]),fit_ratios=(scores(beta.ravel())[0]/ref).tolist(),last_label=int(t.max()))

def run(task,mode,neural=False,scaled=False,tail=False):
    d=Data();aa={};zz={};names=None
    for o in ALL:
        aa[o],names=candidates(o,task,neural,scaled,tail);zz[o]=groups(load(o)['b'],mode)
    name=f'{task}_{mode}{"_neural" if neural else ""}{"_scaled" if scaled else ""}{"_tailmean" if tail else ""}'
    ps={};records=[];folder=OUT/'specialist_gate'/name
    folder.mkdir(parents=True,exist_ok=True)
    for o in ALL:
        pack=mature(d,aa,zz,o)
        if pack is None:
            ps[o]=aa[o][...,0];records.append(dict(origin=o,fit=False));continue
        beta,info=fit(pack,task);weights=zz[o]@beta;ps[o]=(weights*aa[o]).sum(-1)
        # Support protection is time based, never based on this fold's scores.
        # Subsampling for optimization must not falsely remove 2/3 phases.
        seen=np.unique(np.concatenate([np.arange(s,min(s+289,o)) for s in ORIGINS if s<o])%288)
        supported=np.isin((o+np.arange(289))%288,seen)
        ps[o][~supported]=aa[o][...,0][~supported]
        records.append(dict(origin=o,clock_supported=int(supported.sum()),**info))
        print('SPECIALIST_GATE',task,mode,o,info['accepted'],flush=True)
    for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
    row=dict(task=task,mode=mode,neural=neural,scaled=scaled,tail=tail,names=names,records=records,source=sha(__file__),**assess(ps));write(folder/'result.json',row)
    (OUT/'submissions').mkdir(exist_ok=True);csv(d,ps[1728],OUT/'submissions'/f'grid273_R17_{name}.csv')
    print('CANDIDATE_COMPLETE',task,mode,row['mean_metrics'],row['comparison'],flush=True)

def joint(mode,safe=False):
    d=Data();aa={};zz={};names=['round16']+[f'{t}_regime' for t in TASKS[:5]]
    for o in ALL:
        a=load(o);b=a['b']
        p=[b]+[np.load(OUT/'specialist_gate'/f'{t}_{"fixed" if t in ["rmse","mape"] else "regime"}'/f'prediction_{o}.npy') for t in TASKS[:5]]
        if safe:
            # Conditional forecasts are undefined outside their score population;
            # undoing that mismatch needs observable confidence, not true y masks.
            confidence=np.maximum(a['q'][0],1)
            trust=[np.ones_like(b),np.ones_like(b),1/(1+(b/1e4)**2),
                   confidence**2/(confidence**2+1e4**2),confidence**2/(confidence**2+1e5**2)]
            p=[b]+[b+w*np.clip(x-b,-.25*b,.25*b) for x,w in zip(p[1:],trust)]
        aa[o]=np.stack(p,-1);zz[o]=groups(p[0],mode)
    ps={};records=[]
    for o in ALL:
        pack=mature(d,aa,zz,o)
        if pack is None:ps[o]=aa[o][...,0];continue
        beta,info=fit(pack,'joint',.01);pred=((zz[o]@beta)*aa[o]).sum(-1)
        # The deployment gate is learned exclusively from matured labels.
        seen=np.unique(np.concatenate([np.arange(s,min(s+289,o)) for s in ORIGINS if s<o])%288)
        support=np.isin((o+np.arange(289))%288,seen);pred[~support]=aa[o][...,0][~support]
        ps[o]=pred;records.append(dict(origin=o,**info))
    name=mode+('_confidence' if safe else '')
    folder=OUT/'joint_gate'/name;folder.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
    oracle={}
    for o in ORIGINS:
        y=d.values[o:o+289];ix=abs(aa[o]-y[...,None]).argmin(-1)
        oracle[o]=np.take_along_axis(aa[o],ix[...,None],-1)[...,0]
    row=dict(mode=mode,confidence_guard=safe,names=names,records=records,**assess(ps),oracle_NOT_DEPLOYABLE=assess(oracle))
    write(folder/'result.json',row);csv(d,ps[1728],OUT/'submissions'/f'grid273_R17_JOINT_{name}.csv')
    print('JOINT_COMPLETE',name,row['comparison'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',choices=TASKS[:5]+['joint'],required=True);p.add_argument('--mode',choices=['fixed','regime'],default='regime');p.add_argument('--neural',action='store_true');p.add_argument('--safe',action='store_true');p.add_argument('--scaled',action='store_true');p.add_argument('--tail',action='store_true');a=p.parse_args()
    if a.task=='joint':joint(a.mode,a.safe)
    else:run(a.task,a.mode,a.neural,a.scaled,a.tail)
