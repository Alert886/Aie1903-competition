"""Six-parameter predicted-load gating, fitted only on development folds."""
from scipy.optimize import minimize
from common import *
from screen import candidates

def build(data,left,right,origins=DEV):
    base=np.stack([enhanced(o) for o in origins]);truth=np.stack([data.values[o:o+289] for o in origins])
    groups=np.digitize(base,[3e5,1e6]);deltas=[]
    for member in [left,right]:
        d=np.stack([blend(enhanced(o),member[o],'bounded_log',1)-enhanced(o) for o in origins])
        deltas.extend([d*(groups==i) for i in range(3)])
    return base,truth,np.stack(deltas,axis=-1)

def score_gradient(truth,pred,deltas,ref):
    error=pred-truth;ab=np.abs(error);sgn=np.sign(error);rows=[];grads=[]
    for i in range(len(truth)):
        y=truth[i];e=error[i];d=deltas[i];a=ab[i];s=sgn[i]
        rmse=np.sqrt(np.mean(e*e))
        vals=[a.mean(),rmse,(a/y).mean()*100]
        g=[np.mean(s[...,None]*d,axis=(0,1)),np.mean(e[...,None]*d,axis=(0,1))/rmse,np.mean((s/y)[...,None]*d,axis=(0,1))*100]
        for threshold in [3e5,1e6]:
            m=y>=threshold;vals.append((a[m]/y[m]).mean()*100);g.append(np.mean((s[m]/y[m])[:,None]*d[m],axis=0)*100)
        rows.append(np.asarray(vals)/ref[i]);grads.append(np.stack(g)/ref[i,:,None])
    return np.stack(rows),np.stack(grads)

def main():
    data=Data();pool={n:p for _,n,p in candidates()};plan=read_json(ROOT/'gated_plan.json');left=plan['members'][0]
    rows=[];out=ROOT/'runs/gated';out.mkdir(parents=True,exist_ok=True)
    for right in plan['members'][1:]:
        base,truth,d=build(data,pool[left],pool[right]);ref=np.array([[metrics(truth[i],base[i])[m] for m in METRICS] for i in range(3)])
        x0=np.array([.3]*3+[.1]*3);initial,_=score_gradient(truth,base+d@x0,d,ref)
        required=np.argsort(initial,axis=1)[:,:3]
        for penalty in plan['penalties']:
            calls={}
            def calc(x):
                key=tuple(x)
                if key not in calls:
                    calls.clear();calls[key]=score_gradient(truth,base+d@x,d,ref)
                return calls[key]
            def fun(x):
                r,g=calc(x);return float(r.mean()+penalty*np.mean((x-x0)**2)),g.mean((0,1))+2*penalty*(x-x0)/6
            def con(x):
                r,g=calc(x);chosen=np.take_along_axis(r,required,axis=1)
                return np.r_[1.02-r.ravel(),.999-r.mean(1),.999999-chosen.ravel(),.8-x[:3]-x[3:]]
            def jac(x):
                r,g=calc(x);chosen=np.stack([g[i,required[i]] for i in range(3)])
                return np.concatenate([-g.reshape(-1,6),-g.mean(1),-chosen.reshape(-1,6),-np.c_[np.eye(3),np.eye(3)]])
            opt=minimize(fun,x0,jac=True,method='SLSQP',bounds=[(0,.6)]*3+[(0,.3)]*3,
                constraints=[{'type':'ineq','fun':con,'jac':jac}],options={'maxiter':100,'ftol':1e-9})
            pred=base+d@opt.x;p={o:pred[i] for i,o in enumerate(DEV)};r=evaluate(data,p,DEV);r['target_1pct']=bool(r['target_1pct'])
            name=f'{right}_penalty{penalty}';r.update(name=name,members=[left,right],coefficients=opt.x.tolist(),
                penalty=penalty,optimizer_success=bool(opt.success),optimizer_message=str(opt.message),iterations=int(opt.nit))
            rows.append(r)
            for o in DEV:np.save(out/f'{name}_{o}.npy',p[o])
            print('GATED',name,round(100*(1-r['mean_ratio']),4),r['strict_pass'],r['coefficients'],flush=True)
    rows.sort(key=rank);write_json(out/'screen.json',rows)
if __name__=='__main__':main()
