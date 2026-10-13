"""Main-thread integration of independently frozen pure LSTMs; DEV-only fitting."""
from pathlib import Path
import sys,json,time
import numpy as np
from scipy.optimize import minimize
HERE=Path(__file__).resolve().parent;PURE=HERE.parent/'lstm_pure_next';NEXT=HERE.parent/'fusion_next';FRONT=HERE.parent/'fusion_frontier'
sys.path.insert(0,str(HERE.parent/'fusion_balanced'))
from balanced import Scores,hats
sys.path.insert(0,str(NEXT))
from support import Data,DEV,CONFIRM,METRICS,current,metrics,read_json,write_json,sha


def previous(o):return np.load(NEXT/f'runs/tradeoff/seed42/{o}.npy')


def paths(recipe,o):
    # The pure agent's frozen configuration and update count are never reselected here.
    return {'pure':PURE/f"runs/models/{recipe['pure_config']}/seed42/{o}/prediction{recipe['pure_steps']:04}.npy",
            'tree':(FRONT/f'runs/final_models/{o}/tree.npy' if recipe['tree']=='old' else NEXT/f'runs/selected_tree/{o}/log_l1_l7_n300.npy')}


def design(recipe,o):
    p=current(o);g=hats(p) if recipe['structure']=='joint5' else np.eye(3)[np.digitize(p,[3e5,1e6])]
    columns=[];names=[]
    for member,path in paths(recipe,o).items():
        aux=np.load(path,allow_pickle=False);assert aux.shape==p.shape and np.isfinite(aux).all() and (aux>=0).all()
        delta=np.expm1(np.log1p(p)+np.clip(np.log1p(aux)-np.log1p(p),-np.log(1.5),np.log(1.5)))-p
        for j in range(g.shape[-1]):columns.append(delta*g[...,j]);names.append(f'{member}_{j}')
    for j in range(5):columns.append(p*hats(p)[...,j]);names.append(f'calibration_{j}')
    return p,np.stack(columns,-1),names


def report(pp,origins):
    data=Data();rows=[]
    for o in origins:
        score=metrics(data.values[o:o+289],pp[o]);row={'origin':o,'metrics':score}
        for name,base in [('original',current(o)),('previous',previous(o))]:
            ref=metrics(data.values[o:o+289],base);r=np.array([score[k]/ref[k] for k in METRICS])
            row[name]={'ratios':r.tolist(),'wins':int((r<1).sum()),'mean_gain_percent':float(100*(1-r.mean()))}
        rows.append(row)
    result={'folds':rows}
    for name in ['original','previous']:
        r=np.array([f[name]['ratios'] for f in rows]);result[name]={'five_each':bool((r<1).all()),
            'four_each':bool(((r<1).sum(1)>=4).all() and r.max()<=1.02 and r.mean()<1),
            'mean_gain_percent':float(100*(1-r.mean())),'minimum_gain_percent':float(100*(1-r.max()))}
    result['dual_five']=result['original']['five_each'] and result['previous']['five_each']
    return result


def register():
    path=HERE/'joint_protocol.json';assert not path.exists()
    write_json(path,{'time_unix':time.time(),'pure_members':'The two separately frozen pure LSTM configurations, chosen by their DEV-only pure-model study',
        'trees':['old','new'],'structures':['joint3','joint5'],'penalty':.03,'maximum_configurations':8,
        'selection':'Max dual-reference minimum development gain, then best mean among other all-five recipes. Freeze at most two before joint confirmation.',
        'reference':'Per-metric minimum error of strong original and previous tradeoff',
        'source_sha256':sha(__file__),'score_source_sha256':sha(HERE.parent/'fusion_balanced/balanced.py'),
        'development':DEV,'confirmation':CONFIRM,'history_repeatedly_exposed':True,'independent_blind_validation':False})


def search():
    reg=read_json(HERE/'joint_protocol.json');assert reg['source_sha256']==sha(__file__)
    assert reg['score_source_sha256']==sha(HERE.parent/'fusion_balanced/balanced.py')
    assert not (HERE/'runs/joint_frozen.json').exists()
    pure=read_json(PURE/'runs/frozen.json');data=Data();rows=[]
    for i,s in enumerate(pure['selected']):
        for tree in reg['trees']:
            for structure in reg['structures']:
                recipe={'pure_config':s['config']['name'],'pure_steps':s['steps'],'tree':tree,'structure':structure}
                fs=[design(recipe,o) for o in DEV];base=np.stack([f[0] for f in fs]);d=np.stack([f[1] for f in fs]);n=d.shape[-1]
                y=np.stack([data.values[o:o+289] for o in DEV])
                refs=[np.array([[metrics(y[j],p(o))[k] for k in METRICS] for j,o in enumerate(DEV)]) for p in [current,previous]]
                score=Scores(y,base,d,np.minimum(*refs));penalty=reg['penalty']
                def fun(z):
                    r,g=score(z[:-1]);x=z[:-1]
                    return -z[-1]+penalty*np.mean(x*x)+.02*r.mean(),np.r_[2*penalty*x/n+.02*g.mean((0,1)),-1]
                def cons(z):return (1-score(z[:-1])[0]-z[-1]).ravel()
                def jac(z):return np.c_[-score(z[:-1])[1].reshape(-1,n),-np.ones(15)]
                opt=minimize(fun,np.r_[np.zeros(n),-.01],jac=True,method='SLSQP',bounds=[(0,.3)]*(n-5)+[(-.08,.08)]*5+[(-.05,.03)],constraints=[{'type':'ineq','fun':cons,'jac':jac}],options={'maxiter':160,'ftol':1e-10})
                recipe.update(coefficients=opt.x[:-1].tolist(),feature_names=fs[0][2]);name=f'pure{i}_{tree}_{structure}'
                pp={o:np.maximum(base[j]+d[j]@opt.x[:-1],0) for j,o in enumerate(DEV)}
                r=report(pp,DEV);r.update(name=name,recipe=recipe,optimizer_success=bool(opt.success),tau=float(opt.x[-1]))
                folder=HERE/'runs/joint_development'/name;folder.mkdir(parents=True,exist_ok=True)
                for o,p in pp.items():np.save(folder/f'{o}.npy',p)
                rows.append(r);print('JOINT_DEV',name,r['dual_five'],r['original'],flush=True)
    write_json(HERE/'runs/joint_screen.json',rows)
    ranked=sorted(rows,key=lambda r:(not r['dual_five'],-min(r[k]['minimum_gain_percent'] for k in ['original','previous']),-r['original']['mean_gain_percent']))
    selected=[ranked[0]]
    rest=[r for r in ranked if r['dual_five'] and r['name']!=ranked[0]['name']]
    if rest:selected.append(max(rest,key=lambda r:r['original']['mean_gain_percent']))
    write_json(HERE/'runs/joint_frozen.json',{'selected':selected,'time_unix':time.time(),
        'source_sha256':sha(__file__),'registration_sha256':sha(HERE/'joint_protocol.json'),'pure_freeze_sha256':sha(PURE/'runs/frozen.json'),
        'development_inputs_sha256':{r['name']:{str(o):{k:sha(p) for k,p in paths(r['recipe'],o).items()} for o in DEV} for r in selected}})


def predict(recipe,o):
    p,d,names=design(recipe,o);assert names==recipe['feature_names'];return np.maximum(p+d@np.asarray(recipe['coefficients']),0)


def confirm():
    target=HERE/'runs/joint_confirmation.json';assert not target.exists();f=read_json(HERE/'runs/joint_frozen.json')
    assert f['source_sha256']==sha(__file__) and f['registration_sha256']==sha(HERE/'joint_protocol.json') and f['pure_freeze_sha256']==sha(PURE/'runs/frozen.json')
    rows=[]
    for r in f['selected']:
        pp={o:predict(r['recipe'],o) for o in CONFIRM};folder=HERE/'runs/joint_confirmation'/r['name'];folder.mkdir(parents=True,exist_ok=True)
        for o,p in pp.items():np.save(folder/f'{o}.npy',p)
        pp.update({o:np.load(HERE/'runs/joint_development'/r['name']/f'{o}.npy') for o in DEV})
        result=report(pp,sorted(DEV+CONFIRM));result.update(name=r['name'],recipe=r['recipe']);rows.append(result)
        print('JOINT_CONFIRM',r['name'],result['dual_five'],result['original'],result['previous'],flush=True)
    write_json(target,rows)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','search','confirm']);a=p.parse_args();globals()[a.mode]()
