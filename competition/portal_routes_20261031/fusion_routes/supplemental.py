"""Second CPU round: actual coarse targets, leaf quantile forest, pure-output probes and transfers."""
import sys,time,argparse,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import suite as s
import cpu
from suite import *
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor

def save_direction(name,o,a):
    p=OUT/'directions'/name/f'{o}.npy';p.parent.mkdir(parents=True,exist_ok=True);assert np.isfinite(a).all();np.save(p,a)

def coarse(values,o,b):
    raw=np.array(values[:o],dtype=float,order='C',copy=True);x,_,query,_,sd,origins=cpu.examples(raw,o)
    result={};scale=np.maximum(raw.mean(0),1)
    for block,transform in itertools.product([6,12,24],['raw','log']):
        blocks=[np.arange(i,min(289,i+block)) for i in range(0,289,block)];targets=[]
        for origin in origins:
            y=raw[origin:origin+289]
            z=y/scale if transform=='raw' else np.log1p(y)
            targets.append(np.array([z[ix].mean(0) for ix in blocks]).T)
        model=Ridge(alpha=100).fit(x,np.concatenate(targets));coarse=model.predict(query).T
        output=b.copy()
        for j,ix in enumerate(blocks):
            if transform=='raw':
                target=np.maximum(coarse[j]*scale,0);old=b[ix].mean(0)
                output[ix]=b[ix]*(target/np.maximum(old,1e-9))
                zero=old<=1e-9;output[np.ix_(ix,np.flatnonzero(zero))]=target[zero][None]
            else:output[ix]=np.expm1(np.maximum(np.log1p(b[ix])+coarse[j]-np.log1p(b[ix]).mean(0),0))
        result[f'coarse_ridge_{transform}_k{block}']=output
    return result

def qforest(values,o):
    x,y,query,b,sd,origins=cpu.examples(values,o);hs=np.r_[np.arange(0,288,12),288];targets=y[:,hs]
    model=ExtraTreesRegressor(n_estimators=32,max_depth=8,min_samples_leaf=24,max_features=.8,random_state=42,n_jobs=4).fit(x,targets)
    # Conditional target records in leaves, not quantiles across tree means.
    leaf_train=np.stack([tree.apply(x) for tree in model.estimators_]);leaf_query=np.stack([tree.apply(query) for tree in model.estimators_])
    output={q:[] for q in [.35,.4,.5,.6]};rng=np.random.default_rng(42)
    for c in range(CELLS):
        draws=[]
        for tree in range(len(model.estimators_)):
            ids=np.flatnonzero(leaf_train[tree]==leaf_query[tree,c]);ids=rng.choice(ids,min(32,len(ids)),replace=False)
            draws.append(targets[ids])
        pool=np.concatenate(draws)
        for q in output:output[q].append(np.interp(np.arange(289),hs,np.quantile(pool,q,axis=0)))
    return {f'qrf_q{int(q*100)}':np.expm1(np.clip(b+np.array(rows).T*sd,0,23)) for q,rows in output.items()}

def mean_preserving(p,a):
    z=np.log1p(p);mu=z[:288].mean(0);q=np.expm1(np.maximum(mu+a*(z-mu),0));factor=p[:288].mean(0)/np.maximum(q[:288].mean(0),1e-12)
    q*=factor;return q

def pure_panel():
    d=Data();members=[available_members(o) for o in DEV];names=sorted(set.intersection(*[set(m) for m in members]));names=[n for n in names if n.startswith(('scratch_','pure_'))]
    refs=[metrics(d.values[o:o+289],seasonal(d.values,o)) for o in DEV];rows=[]
    for n in names:rows.append(dict(name=n,**compare([metrics(d.values[o:o+289],m[n]) for o,m in zip(DEV,members)],refs)))
    return members,sorted(rows,key=lambda r:-r['gain_percent'])

def run():
    d=Data();panel,ranking=pure_panel();selected=ranking[:8];records=[];pure_reports=[]
    if not selected:raise RuntimeError('No scratch predictions are ready')
    for o,members in zip(DEV,panel):
        b=baseline(d.values,o);clip=lambda p:np.clip(p-b,-.5*b,.5*b);start=time.time()
        for name,p in {**coarse(d.values,o,b),**qforest(d.values,o)}.items():
            save_direction(name,o,clip(p));target=OUT/'supplemental_members'/name/f'{o}.npy';target.parent.mkdir(parents=True,exist_ok=True);np.save(target,p)
        for a in [.7,.8,.9,1.05,1.1]:save_direction(f'damping_{a}',o,clip(mean_preserving(b,a)))
        old=load(OLD/'runs/predictions'/f'lstm_{o}.npy') if TRACK=='cell30' else members['scratch_normal_short_250']
        for row in selected:
            n=row['name'];new=members[n]
            save_direction('transfer_add_'+n,o,np.clip(new-old,-.5*b,.5*b))
            save_direction('transfer_relative_'+n,o,np.clip(b*(new-old)/(old+1),-.5*b,.5*b))
        pure=members[selected[0]['name']];yp=d.values[o:o+289];ref=metrics(yp,pure)
        altered={'phase':phase(d.values,o,pure),'profile_amplitude':ecdf(d.values[o-288:o],pure,'iqr')}
        for a in [.7,.8,.9,1.05,1.1]:altered[f'damping{a}']=mean_preserving(pure,a)
        for factor in [.98,.99,1.01,1.02]:altered[f'scale{factor}']=pure*factor
        for name,p in altered.items():
            # A pure probe remains pure; only its separately bounded delta enters mixed candidate.
            save_direction('pure_output_'+name,o,np.clip(p-pure,-.5*b,.5*b))
            pure_reports.append(dict(origin=o,method=name,base=selected[0]['name'],metrics=metrics(yp,p),reference=ref))
        # Fixed repeat of a declared ECDF shape update, explicitly a dose probe.
        p=b.copy()
        for repeat in [1,2,3]:
            p=p+.2*np.clip(ecdf(d.values[o-288:o],p,'anchored')-p,-.5*p,.5*p)
            save_direction('repeat_ecdf_'+str(repeat),o,clip(p))
        raw=rawbase(o);save_direction('native_unroll_anchor',o,raw-b)
        names=['chronos','timesfm',selected[0]['name'],'cpu_ridge100','cpu_extra_trees']
        for n in names:save_direction('native_unroll_'+n,o,np.clip(members[n]-raw,-.5*raw,.5*raw))
        records.append(dict(origin=o,pure_selected=[r['name'] for r in selected],seconds=time.time()-start))
        print('SUPPLEMENTAL',TRACK,o,time.time()-start,flush=True)
    write(OUT/'supplemental.json',dict(source=sha(__file__),records=records,pure_ranking=ranking,pure_output_reports=pure_reports,heldout_scored=False,
        notes=['Coarse ridge fits independent coarse labels; it is not smoothing existing fine forecasts.',
               'Quantile forest pools observed targets in matched leaves; it is not quantiles of tree point estimates.',
               'Repeated ECDF uses fixed0.2 strength and does not claim to reproduce the obsolete217-cell fitted coefficients.']))

def unroll():
    panel,ranking=pure_panel();members=['chronos','timesfm',ranking[0]['name'],'cpu_ridge100','cpu_extra_trees']
    names=['native_unroll_anchor']+['native_unroll_'+n for n in members]+['calibration_global']
    rows=[]
    for excluded in [None,*range(5)]:
        row=fit('native_special_unroll_'+str(excluded),names,[(1,1)]+[(0,.2)]*5+[(-.005,.005)],None if excluded is None else [k for k in range(5) if k!=excluded])
        rows.append(row);print('UNROLL',TRACK,excluded,row['gain_percent'],row['qualifies_dev'],flush=True)
    write(OUT/'unroll_search.json',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['build','unroll']);a=p.parse_args();(run if a.mode=='build' else unroll)()
