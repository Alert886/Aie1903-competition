"""Development-only convex output combinations with four strict metric constraints per origin."""
import argparse
from scipy.optimize import minimize
from support import *
from screen_next import candidates,bounded
from calibration import design
from gated import score_gradient


def solve(member,name,family):
    data=Data();base=np.stack([current(o) for o in DEV]);y=np.stack([data.values[o:o+289] for o in DEV])
    masks=np.eye(3)[np.digitize(base,[3e5,1e6])]
    dm=np.stack([bounded(current(o),member[o])-current(o) for o in DEV])[...,None]*masks
    dc=np.stack([design(base[i],o,'smooth_load') for i,o in enumerate(DEV)])
    d=np.concatenate([dm,dc],-1);n=d.shape[-1]
    ref=np.array([[metrics(y[i],base[i])[k] for k in METRICS] for i in range(3)])
    records=[]
    for spare in [0,1,2,3,4]:
        required=[j for j in range(5) if j!=spare]
        penalty=.03;memo={}
        def calc(x):
            key=tuple(x)
            if key not in memo:memo.clear();memo[key]=score_gradient(y,base+d@x,d,ref)
            return memo[key]
        def fun(x):
            r,g=calc(x);return r.mean()+penalty*np.mean(x*x),g.mean((0,1))+2*penalty*x/n
        def con(x):
            r,g=calc(x);return np.r_[1.02-r.ravel(),.99999-r[:,required].ravel(),.99999-r.mean(1)]
        def jac(x):
            r,g=calc(x);return np.concatenate([-g.reshape(-1,n),-g[:,required].reshape(-1,n),-g.mean(1)])
        opt=minimize(fun,np.r_[[.05]*3,[0.]*5],jac=True,method='SLSQP',bounds=[(0,.5)]*3+[(-.08,.08)]*5,
            constraints=[{'type':'ineq','fun':con,'jac':jac}],options={'maxiter':60,'ftol':1e-8})
        recipe={'family':family,'member':name,'coefficients':opt.x.tolist(),'calibration':'smooth_load','penalty':penalty,'spared_metric':METRICS[spare]}
        predictions={o:np.maximum(base[i]+d[i]@opt.x,0) for i,o in enumerate(DEV)};r=evaluate(predictions)
        key=f'{name}_spare{METRICS[spare]}';r.update(name=key,recipe=recipe,optimizer_success=bool(opt.success));records.append(r)
        save_predictions(ROOT/'runs/refit'/key,predictions)
        print('REFIT',key,round(100*(1-r['mean_ratio']),5),r['strict_pass'],[x['wins'] for x in r['folds']],flush=True)
    return records


def main():
    p=argparse.ArgumentParser();p.add_argument('--families',nargs='+',default=['tree','neural']);p.add_argument('--top',type=int,default=3);a=p.parse_args()
    pool={n:(f,ps) for f,n,ps in candidates()};screen=read_json(ROOT/'runs/screen.json')
    selected=[]
    for family in a.families:
        for r in screen:
            if r['family']!=family or r['name'] in selected:continue
            selected.append(r['name'])
            if sum(pool[n][0]==family for n in selected)>=a.top:break
    out=ROOT/'runs/refit';out.mkdir(parents=True,exist_ok=True);records=[]
    for name in selected:
        target=out/(name+'_screen.json')
        if target.exists():records.extend(read_json(target));continue
        family,ps=pool[name];rows=solve(ps,name,family);write_json(target,rows);records.extend(rows)
    records.sort(key=rank);write_json(out/'screen.json',records)


if __name__=='__main__':main()
