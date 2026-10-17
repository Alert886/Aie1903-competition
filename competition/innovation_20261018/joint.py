"""Finite four-family ensemble. DEV selection precedes any new CONF scoring."""
from pathlib import Path
import os,sys,json,argparse
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np
from scipy.optimize import minimize
import common as c
ROOT=Path(__file__).resolve().parent
FAMILIES={
 'tirex':('foundation_multivariate_20261018','protocol.json','runs/forecasts'),
 'toto':('foundation_toto_20261018','protocol_v2.json','runs_v2/forecasts'),
 'moirai':('foundation_moirai_20261018','protocol.json','runs/experts'),
 'granite':('foundation_granite_20261018','protocol.json','runs/forecasts')}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):c.write_json(p,x)
def register():
    p=ROOT/'joint_protocol.json';assert not p.exists()
    write(p,dict(source_sha256=c.sha(__file__),common_sha256=c.sha(ROOT/'common.py'),
        metric_sha256=c.sha(ROOT.parent/'lstm_scratch/lstm_lab/core.py'),data=c.Data().fingerprint,
        baseline_sha256={str(o):c.sha(c.BASE/f'{o}.npy') for o in c.ALL+[1728]},families=FAMILIES,
        dev=c.DEV,confirmation=c.CONF,quantiles=[.3,.4,.5],
        representatives='Each family: lowest standalone mean ratio; plus distinct expert with most negative infinitesimal mean-error derivative from latest baseline. Ties lexicographic. At most 8 experts.',
        fitting='Nonnegative expert coefficients <=0.6, total <=0.6, baseline calibration [-0.01,0.01]. Objective mean of five relative errors plus lambda*sum(all coefficients_squared INCLUDING calibration). lambda in [0,0.01].',
        constraints='All 15 DEV fold-metric ratios <=1.02; run six predetermined constraint sets: all 5 mean ratios <=1, or each of 5 possible subsets of 4 mean ratios <=1.',
        selection='Require >=4 actual mean improvements, positive mean gain, majority DEV overall improved, max single ratio <=1.02. Freeze at most 2: best 5-metric if any, then best mean distinct eligible recipe; prefer lower total model weight on ties. Matched calibration-only controls.',
        max_joint_fits=12,max_control_fits=12,allow_four_metrics=True,
        note='User explicitly relaxed to >=4 mean improvements. All history previously reused. This is exploratory historical evaluation, not independent blind validation.'))
    print('JOINT_REGISTERED',c.sha(p))
def guard():
    p=read(ROOT/'joint_protocol.json');assert p['source_sha256']==c.sha(__file__)
    assert p['common_sha256']==c.sha(ROOT/'common.py')
    assert p['metric_sha256']==c.sha(ROOT.parent/'lstm_scratch/lstm_lab/core.py')
    assert p['data']==c.Data().fingerprint
    for o,h in p['baseline_sha256'].items():assert h==c.sha(c.BASE/f'{o}.npy')
    return p
def experts(family):
    directory,protocol,_=FAMILIES[family];p=read(ROOT.parent/directory/protocol)
    rows=[]
    for cfg in p['configs']:
        for q in [.3,.4,.5]:
            rows.append(dict(family=family,config=cfg['name'],quantile=q,name=f'{family}:{cfg["name"]}:q{q}'))
    return rows
def prediction(e,o):
    directory,protocol,subdir=FAMILIES[e['family']];root=ROOT.parent/directory
    if e['family']=='moirai':
        info=read(root/'runs/native'/e['config']/str(o)/'metadata.json')
        assert info['protocol_sha256']==c.sha(root/protocol)
        record=info['registered_predictions'][str(e['quantile'])]
        file=ROOT.parent/record['path'];assert c.sha(file)==record['sha256']
        a=np.load(file,allow_pickle=False)
    else:
        file=root/subdir/e['config']/f'{o}.npy';info=read(file.with_suffix('.json'))
        assert info['protocol_sha256']==c.sha(root/protocol)
        assert c.sha(file)==info.get('prediction_sha256',info.get('sha256'))
        raw=np.load(file,allow_pickle=False);qs=np.array(info['quantiles'])
        assert raw.shape==(217,len(qs),289) and (np.diff(qs)>0).all()
        q=e['quantile'];assert qs[0]<=q<=qs[-1]
        hi=min(max(1,int(np.searchsorted(qs,q))),len(qs)-1);lo=hi-1;w=(q-qs[lo])/(qs[hi]-qs[lo])
        a=((1-w)*raw[:,lo]+w*raw[:,hi]).T
    assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
    return a
class Score:
    def __init__(self,es,origins=c.DEV):
        self.origins=origins;d=c.Data();self.y=np.stack([d.values[o:o+289].ravel() for o in origins])/1e6
        self.b=np.stack([c.current(o).ravel() for o in origins])/1e6;self.n=self.y.shape[1];f=len(origins)
        directions=[np.stack([prediction(e,o).ravel() for o in origins])/1e6-self.b for e in es]
        self.d=np.stack(directions+[self.b],-1);self.k=self.d.shape[-1]
        self.w=np.zeros((f,4,self.n));self.w[:,0]=1/self.n;self.w[:,1]=100/self.y/self.n
        for i in range(f):
            for j,t in enumerate([.3,1.]):
                mask=self.y[i]>=t;self.w[i,2+j,mask]=100/self.y[i,mask]/mask.sum()
        self.ref=np.array([[c.metrics(d.values[o:o+289],c.current(o))[k] for k in c.METRICS] for o in origins]);self.ref[:,:2]/=1e6
        self.cached=None
    def calc(self,x):
        if self.cached is not None and np.array_equal(x,self.cached[0]):return self.cached[1:]
        e=self.b+np.einsum('fnk,k->fn',self.d,x)-self.y;se=np.sign(e)
        rmse=np.sqrt((e*e).mean(1));v=np.einsum('fmn,fn->fm',self.w,np.abs(e))
        g=np.einsum('fmn,fn,fnk->fmk',self.w,se,self.d)
        rg=np.einsum('fn,fnk->fk',e,self.d)/self.n/rmse[:,None]
        ratios=np.column_stack([v[:,0],rmse,v[:,1:]])/self.ref
        gradients=np.concatenate([g[:,:1],rg[:,None],g[:,1:]],1)/self.ref[...,None]
        self.cached=(np.array(x,copy=True),ratios,gradients);return ratios,gradients
    def predictions(self,x):return {o:(self.b[i]+self.d[i]@x).reshape(289,217)*1e6 for i,o in enumerate(self.origins)}
def fit(score,excluded,penalty):
    k=score.k;protected=[i for i in range(5) if i!=excluded]
    def fun(x):
        v,g=score.calc(x);return v.mean()+penalty*np.sum(x*x),g.mean((0,1))+2*penalty*x
    def cons(x):
        v,g=score.calc(x)
        return np.r_[.6-x[:-1].sum(),(1.02-v).ravel(),1-v.mean(0)[protected]],np.vstack([
            np.r_[-np.ones(k-1),0],-g.reshape(-1,k),-g.mean(0)[protected]])
    r=minimize(lambda x:fun(x)[0],np.zeros(k),jac=lambda x:fun(x)[1],method='SLSQP',
        bounds=[(0,.6)]*(k-1)+[(-.01,.01)],constraints=[dict(type='ineq',fun=lambda x:cons(x)[0],jac=lambda x:cons(x)[1])],
        options=dict(maxiter=250,ftol=1e-10))
    info=c.report(score.predictions(r.x),score.origins)
    assert np.allclose(score.calc(r.x)[0],[f['ratios'] for f in info['folds']],rtol=1e-10,atol=1e-10)
    return dict(excluded_metric=None if excluded is None else c.METRICS[excluded],penalty=penalty,coefficients=r.x.tolist(),
        optimizer_success=bool(r.success),optimizer_message=str(r.message),minimum_slack=float(cons(r.x)[0].min()),
        valid=bool(r.success and cons(r.x)[0].min()>=-1e-7),report=info)
def select():
    guard();folder=ROOT/'joint';assert not (folder/'frozen.json').exists()
    representatives=[];all_rows=[]
    for family in FAMILIES:
        rows=[]
        for e in experts(family):
            s=Score([e]);v,g=s.calc(np.zeros(2));r=c.report({o:prediction(e,o) for o in c.DEV},c.DEV)
            rows.append(dict(expert=e,report=r,directional_derivative=float(g[:,:,0].mean())))
        first=min(rows,key=lambda r:(-r['report']['mean_gain_percent'],r['expert']['name']))
        second=min([r for r in rows if r is not first],key=lambda r:(r['directional_derivative'],r['expert']['name']))
        representatives.extend([first['expert'],second['expert']]);all_rows.extend(rows)
    write(folder/'standalone_development.json',all_rows)
    write(folder/'representatives.json',representatives)
    s=Score(representatives);rows=[];controls=[];ctrl=Score([])
    for penalty in [0,.01]:
        for excluded in [None,0,1,2,3,4]:
            row=fit(s,excluded,penalty);rows.append(row);controls.append(fit(ctrl,excluded,penalty))
            print('FIT',penalty,excluded,row['report']['mean_gain_percent'],row['report']['metric_wins'],row['valid'],flush=True)
    write(folder/'development.json',dict(candidates=rows,controls=controls))
    eligible=[r for r in rows if r['valid'] and r['report']['eligible'] and sum(r['coefficients'][:-1])>1e-5]
    key=lambda r:(-r['report']['mean_gain_percent'],sum(r['coefficients'][:-1]))
    five=sorted([r for r in eligible if r['report']['preferred']],key=key);chosen=five[:1]
    for r in sorted(eligible,key=key):
        if not any(np.allclose(r['coefficients'],v['coefficients'],rtol=0,atol=1e-5) for v in chosen):chosen.append(r)
        if len(chosen)==2:break
    sources={f:dict(protocol_sha256=c.sha(ROOT.parent/d/p)) for f,(d,p,_) in FAMILIES.items()}
    inputs={}
    for family,(d,p,subdir) in FAMILIES.items():
        root=ROOT.parent/d
        for e in experts(family):
            for o in c.DEV:
                if family=='moirai':
                    meta=root/'runs/native'/e['config']/str(o)/'metadata.json'
                    files=[meta,ROOT.parent/read(meta)['registered_predictions'][str(e['quantile'])]['path']]
                else:
                    meta=root/subdir/e['config']/f'{o}.json';files=[meta,meta.with_suffix('.npy')]
                for file in files:inputs[file.relative_to(ROOT.parent).as_posix()]=c.sha(file)
    write(folder/'frozen.json',dict(selected=chosen,experts=representatives,source_protocols=sources,
        development_input_sha256=inputs,
        protocol_sha256=c.sha(ROOT/'joint_protocol.json'),development_sha256=c.sha(folder/'development.json'),
        standalone_sha256=c.sha(folder/'standalone_development.json'),representatives_sha256=c.sha(folder/'representatives.json')))
    print('FROZEN',[(r['report']['mean_gain_percent'],r['report']['metric_wins']) for r in chosen],flush=True)
def frozen():
    guard();f=read(ROOT/'joint/frozen.json')
    assert f['protocol_sha256']==c.sha(ROOT/'joint_protocol.json')
    for file,key in [('development.json','development_sha256'),('standalone_development.json','standalone_sha256'),('representatives.json','representatives_sha256')]:assert c.sha(ROOT/'joint'/file)==f[key]
    for family,record in f['source_protocols'].items():
        d,p,_=FAMILIES[family];assert record['protocol_sha256']==c.sha(ROOT.parent/d/p)
    for file,h in f['development_input_sha256'].items():assert h==c.sha(ROOT.parent/file),file
    return f
def evaluate():
    f=frozen();out=[]
    for i,row in enumerate(f['selected']):
        co=np.array(row['coefficients']);pred={};folder=ROOT/f'joint/candidate_{i}';folder.mkdir(parents=True,exist_ok=True)
        for o in c.ALL+[1728]:
            b=c.current(o);pred[o]=b*(1+co[-1])
            for e,w in zip(f['experts'],co[:-1]):
                if w!=0:pred[o]+=w*(prediction(e,o)-b)
            assert np.isfinite(pred[o]).all() and (pred[o]>=0).all();np.save(folder/f'{o}.npy',pred[o])
        assert np.allclose([v['ratios'] for v in c.report(pred,c.DEV)['folds']],
                           [v['ratios'] for v in row['report']['folds']],rtol=1e-10,atol=1e-10)
        out.append(dict(candidate=i,recipe=row,all=c.report(pred,c.ALL),confirmation=c.report(pred,c.CONF),
            predictions={str(o):c.sha(folder/f'{o}.npy') for o in c.ALL+[1728]}))
    write(ROOT/'joint/audit.json',out);print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','select','evaluate']);a=p.parse_args()
    {'register':register,'select':select,'evaluate':evaluate}[a.mode]()
