"""Fixed follow-up: diversity from genuinely different tree training objectives."""
from pathlib import Path
import argparse, json, os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import balanced as b
sys.path.insert(0,str(b.NEXT))
import trees as old_trees
from cpu_models import absolute_weights
import lightgbm as lgb

OBJECTIVES=['linear_l1','linear_five','log_quantile40']
LEAVES=[7,15]
STRUCTURES=['joint3','joint5']


def branches():return [f'{obj}_l{leaves}_n150' for obj in OBJECTIVES for leaves in LEAVES]
def cached(branch,origin):return b.NEXT/f'runs/trees/{origin}/{branch}.npy'
def config(branch):
    head,tail=branch.rsplit('_l',1);return head,int(tail.split('_')[0])


def register():
    path=ROOT/'protocol.json';assert not path.exists()
    b.write(path,{'created_unix':time.time(),'reason':'Different tree training losses may provide error directions absent from the first log-L1 branch. First-round frozen recipes and all prior records remain unchanged.',
        'configuration_count':12,'branches':branches(),'structures':STRUCTURES,'penalty':.03,
        'reference':'Per-fold per-metric minimum error of strong baseline and previous tradeoff.',
        'development_origins':b.DEV,'confirmation_origins':b.CONFIRM,
        'selection':'Sort by all-five dual-reference pass, minimum dual-reference improvement, then mean improvement. Freeze at most three distinct tree branches before any confirmation scoring; verify selected DEV tree retraining against cached outputs first. No confirmation-driven refitting.',
        'maximum_frozen':3,'historical_windows_exposed_repeatedly':True,'independent_holdout':False,
        'bounds':'Identical to first-round joint3/joint5; two nonnegative bounded branches each at most .3, five calibration coefficients in [-.08,.08].',
        'source_sha256':b.sha(__file__),'parent_source_sha256':b.sha(b.ROOT/'balanced.py'),
        'tree_source_sha256':b.sha(b.NEXT/'trees.py'),'data_fingerprint':b.Data().fingerprint,
        'cache_sha256':{branch:{str(o):b.sha(cached(branch,o)) for o in b.DEV} for branch in branches()},
        'parent_registration_sha256':b.sha(b.ROOT/'protocol.json')})
    b.write(ROOT/'environment.json',{'python':sys.version,'numpy':np.__version__,'scipy':__import__('scipy').__version__,'pandas':__import__('pandas').__version__,'lightgbm':lgb.__version__})


def tree_prediction(branch,origin):
    path=cached(branch,origin) if origin in b.DEV else ROOT/f'runs/trees/{branch}/{origin}/prediction.npy'
    if origin in b.DEV:
        assert b.sha(path)==b.read(ROOT/'protocol.json')['cache_sha256'][branch][str(origin)]
    else:
        assert b.sha(path)==b.read(path.parent/'complete.json')['prediction_sha256']
    return np.load(path,allow_pickle=False)


def design(branch,structure,origin):
    inp=b.inputs(origin);base=inp['baseline'];load=b.hats(base)
    groups=load if structure=='joint5' else np.eye(3)[np.digitize(base,[3e5,1e6])]
    cols=[];names=[]
    for member,pred in [('tree',tree_prediction(branch,origin)),('neural',inp['neural'])]:
        delta=np.expm1(np.log1p(base)+np.clip(np.log1p(pred)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
        for k in range(groups.shape[-1]):cols.append(delta*groups[...,k]);names.append(f'{member}_load{k}')
    count=len(cols)
    for k in range(5):cols.append(base*load[...,k]);names.append(f'calibration_load{k}')
    return base,np.stack(cols,-1),names,count


def fit(branch,structure):
    data=b.Data();fs=[design(branch,structure,o) for o in b.DEV]
    base=np.stack([f[0] for f in fs]);d=np.stack([f[1] for f in fs]);y=np.stack([data.values[o:o+289] for o in b.DEV])
    ref=np.minimum(*[np.array([[b.metrics(y[i],b.inputs(o)[name])[k] for k in b.METRICS] for i,o in enumerate(b.DEV)]) for name in ['baseline','tradeoff']])
    scores=b.Scores(y,base,d,ref);n=d.shape[-1];penalty=.03
    def fun(z):
        r,g=scores(z[:-1]);return -z[-1]+penalty*np.mean(z[:-1]**2)+.02*r.mean(),np.r_[2*penalty*z[:-1]/n+.02*g.mean((0,1)),-1]
    def con(z):return (1-scores(z[:-1])[0]-z[-1]).ravel()
    def jac(z):return np.c_[-scores(z[:-1])[1].reshape(-1,n),-np.ones(15)]
    start=time.perf_counter();opt=minimize(fun,np.r_[np.zeros(n),-.01],jac=True,method='SLSQP',
        bounds=[(0,.3)]*fs[0][3]+[(-.08,.08)]*5+[(-.05,.03)],constraints=[{'type':'ineq','fun':con,'jac':jac}],options={'maxiter':160,'ftol':1e-10})
    name=f'{branch}_{structure}';ps={o:np.maximum(base[i]+d[i]@opt.x[:-1],0) for i,o in enumerate(b.DEV)}
    out=ROOT/f'runs/development/{name}';out.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():np.save(out/f'{o}.npy',p)
    row=b.report(ps,b.DEV);row.update(name=name,branch=branch,structure=structure,coefficients=opt.x[:-1].tolist(),feature_names=fs[0][2],penalty=penalty,
        tau=float(opt.x[-1]),optimizer_success=bool(opt.success),optimizer_message=str(opt.message),iterations=int(opt.nit),seconds=time.perf_counter()-start)
    b.write(out/'result.json',row)
    print('FIT',name,'dual5',row['dual_five'],'base5',row['baseline']['all_five'],'gain%',round(row['baseline']['mean_gain_percent'],5),
        'dual margin%',round(min(row[k]['weakest_gain_percent'] for k in ['baseline','tradeoff']),5),flush=True)
    return row


def search():
    reg=b.read(ROOT/'protocol.json');assert reg['source_sha256']==b.sha(__file__);assert not (ROOT/'runs/frozen.json').exists()
    rows=[]
    for branch in branches():
        for structure in STRUCTURES:
            target=ROOT/f'runs/development/{branch}_{structure}/result.json'
            rows.append(b.read(target) if target.exists() else fit(branch,structure));b.write(ROOT/'runs/screen.json',rows)


def freeze():
    target=ROOT/'runs/frozen.json';assert not target.exists();rows=b.read(ROOT/'runs/screen.json');assert len(rows)==12
    rows.sort(key=lambda r:(not r['dual_five'],-min(r[k]['weakest_gain_percent'] for k in ['baseline','tradeoff']),-r['baseline']['mean_gain_percent']))
    selected=[]
    for row in rows:
        if row['branch'] not in [r['branch'] for r in selected]:selected.append(row)
        if len(selected)==3:break
    b.write(target,{'selected':selected,'created_unix':time.time(),'source_sha256':b.sha(__file__),'protocol_sha256':b.sha(ROOT/'protocol.json')})
    print('FROZEN',[r['name'] for r in selected],flush=True)


def train_branch(branch,origin,prepared=None):
    out=ROOT/f'runs/trees/{branch}/{origin}';out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        record=b.read(out/'complete.json');assert record['source_sha256']==b.sha(__file__)
        assert b.sha(out/'prediction.npy')==record['prediction_sha256'];return record
    start=time.perf_counter();history=b.Data().values[:origin].copy()
    if prepared is None:
        x,y,p,t=old_trees.bank(history,origin);future=old_trees.extra(history,origin)
        prepared=(x.reshape(-1,x.shape[-1]),y.ravel(),p.ravel(),t,future.reshape(-1,future.shape[-1]))
    x,y,p,t,fx=prepared;assert max(t)<origin
    objective,leaves=config(branch);w,r2=absolute_weights(y,p);now=old_trees.raw(origin)
    target=np.clip(y/(p+1)-1,-.99,3) if objective.startswith('linear') else np.clip(np.log1p(y)-np.log1p(p),-3,3)
    def five(pred,dataset):
        estimate=(p+1)*(1+pred);e=estimate-y;eps=.025*y+1000;norm=np.sqrt(e*e+eps*eps)
        rr=max(float(np.sqrt(np.mean(e*e))),1)*np.sqrt(r2)
        grad=(w*e/norm+e/rr)*(p+1);hess=(w*eps*eps/(norm**3)+1/rr)*(p+1)**2
        return grad,np.maximum(hess,1e-4)
    params={'objective':five if objective=='linear_five' else ('quantile' if objective=='log_quantile40' else 'regression_l1'),
        'alpha':.4,'learning_rate':.025,'num_leaves':leaves,'min_data_in_leaf':1500,'lambda_l2':100.,'max_bin':127,
        'verbosity':-1,'num_threads':4,'seed':42,'deterministic':True,'force_col_wise':True}
    weight=None if objective=='linear_five' else np.clip(w*(p+1),.05,50.)
    model=lgb.train(params,lgb.Dataset(x,label=target,weight=weight,categorical_feature=[12]),num_boost_round=300)
    (out/'model.txt').write_text(model.model_to_string(num_iteration=150),encoding='utf-8')
    correction=model.predict(fx,num_iteration=150).reshape(289,217)
    pred=(now+1)*(1+np.clip(correction,-.6,1.))-1 if objective.startswith('linear') else np.expm1(np.log1p(now)+np.clip(correction,-1,1))
    pred=np.maximum(pred,0);np.save(out/'prediction.npy',pred)
    saved=lgb.Booster(model_file=str(out/'model.txt')).predict(fx,num_threads=4).reshape(289,217)
    assert np.array_equal(correction,saved)
    difference=float(np.max(np.abs(pred-np.load(cached(branch,origin))))) if origin in b.DEV else None
    if difference is not None:assert difference==0.,('DEV cache mismatch',branch,origin,difference)
    record={'origin':origin,'branch':branch,'source_sha256':b.sha(__file__),'old_tree_source_sha256':b.sha(b.NEXT/'trees.py'),
        'prediction_sha256':b.sha(out/'prediction.npy'),'weight_sha256':b.sha(out/'model.txt'),'seed':42,'training_rounds':300,'prediction_rounds':150,
        'max_label_index':int(max(t)),'dev_cache_max_difference':difference,'reload_exact':True,'seconds':time.perf_counter()-start}
    b.write(out/'complete.json',record);print('TRAIN',branch,origin,'DEV difference',difference,'seconds',round(record['seconds'],2),flush=True)
    return record


def train():
    frozen=b.read(ROOT/'runs/frozen.json');assert frozen['source_sha256']==b.sha(__file__)
    reg=b.read(ROOT/'protocol.json');assert reg['tree_source_sha256']==b.sha(b.NEXT/'trees.py')
    selected=[r['branch'] for r in frozen['selected']];records=[]
    # All three development cache checks finish before any confirmation training/scoring.
    for stage,origins in [('development',b.DEV),('confirmation_and_final',b.CONFIRM+[1728])]:
        for origin in origins:
            history=b.Data().values[:origin].copy();x,y,p,t=old_trees.bank(history,origin);future=old_trees.extra(history,origin)
            prepared=(x.reshape(-1,x.shape[-1]),y.ravel(),p.ravel(),t,future.reshape(-1,future.shape[-1]))
            for branch in selected:records.append(train_branch(branch,origin,prepared))
            b.write(ROOT/'runs/training.json',records)
        if stage=='development':
            assert all(r['dev_cache_max_difference']==0 for r in records)
            b.write(ROOT/'runs/development_retrain_verified.json',{'verified':True,'records':records.copy(),'time_unix':time.time()})


def predict(recipe,origin):
    base,d,names,_=design(recipe['branch'],recipe['structure'],origin);assert names==recipe['feature_names']
    return np.maximum(base+d@np.asarray(recipe['coefficients']),0)


def confirm():
    out=ROOT/'runs/confirmation.json';assert not out.exists()
    assert b.read(ROOT/'runs/development_retrain_verified.json')['verified']
    frozen=b.read(ROOT/'runs/frozen.json');assert frozen['source_sha256']==b.sha(__file__)
    assert frozen['protocol_sha256']==b.sha(ROOT/'protocol.json');rows=[]
    for recipe in frozen['selected']:
        ps={o:predict(recipe,o) for o in b.CONFIRM};folder=ROOT/f'runs/confirmation/{recipe["name"]}';folder.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(folder/f'{o}.npy',p)
        row={'name':recipe['name'],'confirmation':b.report(ps,b.CONFIRM)}
        ps.update({o:np.load(ROOT/f'runs/development/{recipe["name"]}/{o}.npy') for o in b.DEV});row['all_six']=b.report(ps,b.ALL);rows.append(row)
        print('CONFIRM',row['name'],row['all_six']['baseline'],row['all_six']['tradeoff'],flush=True)
    b.write(out,{'results':rows,'source_sha256':b.sha(__file__),'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),'time_unix':time.time()})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','search','freeze','train','confirm']);args=parser.parse_args();globals()[args.command]()
