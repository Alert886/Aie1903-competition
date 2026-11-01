"""Follow-up three-direction fusion, fitted only on already visible outcomes."""
from scipy.optimize import minimize
from round05_fusion import metric_function
from round06_protocol import *

NAMES=['pure/ensemble/'+('harmonic3_250' if TRACK=='cell30' else 'harmonic1_500'),
       'calibration/timesfm_log1p_none_confidenceFalse','transforms/timesfm_sqrt_confidenceFalse']
PRIOR=np.array([0.,.25,0.]);CAPS=[.5,1.,1.]

def fit(y,b,d,times,penalty):
    _,ix,count=np.unique(times,return_inverse=True,return_counts=True);measure=metric_function(y,b,d,1/count[ix])
    def objective(beta):
        ratios,grad=measure(beta);diff=beta-PRIOR
        return ratios.mean()+penalty*np.dot(diff,diff),grad.mean(0)+2*penalty*diff
    sol=minimize(objective,PRIOR.copy(),jac=True,method='SLSQP',bounds=[(0,c) for c in CAPS],
        constraints=[dict(type='ineq',fun=lambda x:1-x.sum(),jac=lambda x:-np.ones(3)),
                     dict(type='ineq',fun=lambda x:1.01-measure(x)[0],jac=lambda x:-measure(x)[1])],
        options=dict(maxiter=300,ftol=1e-11))
    accepted=bool(sol.success and sol.x.sum()<=1.000001 and measure(sol.x)[0].max()<=1.010001 and sol.fun<=objective(PRIOR)[0]+1e-8)
    return sol.x if accepted else PRIOR.copy(),dict(success=bool(sol.success),accepted=accepted,message=str(sol.message),objective=float(sol.fun))

def main():
    register();d=Data();out=OUT/'joint';out.mkdir(exist_ok=True)
    reg=dict(source=sha(__file__),members=NAMES,prior=PRIOR.tolist(),caps=CAPS,sum_cap=1,
        penalties=[.002,.02],training_metric_cap=1.01,inner_guard=[False,True],
        selection_note='Members chosen after exposed-history branch review, not independent model selection.',exposed_history=True)
    path=out/'registration.json'
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    bases={o:baseline(o) for o in ORIGINS};directions={o:np.stack([(np.load(OUT/n/f'prediction_{o}.npy')-b)/weight for n,weight in zip(NAMES,[.2,.25,.25])],-1) for o,b in bases.items()}
    rows=[]
    for penalty in reg['penalties']:
        ps={False:{},True:{}};records=[]
        for o,b in bases.items():
            yy=[];bb=[];dd=[];tt=[];leads=[]
            for s in ORIGINS:
                if s>=o:continue
                n=min(289,o-s);yy.append(d.values[s:s+n]);bb.append(bases[s][:n]);dd.append(directions[s][:n]);tt.extend(range(s,s+n));leads.extend(range(n))
            if not tt:
                for guard in ps:ps[guard][o]=b+directions[o]@PRIOR
                records.append(dict(origin=o,weights=PRIOR.tolist(),last_label=None));continue
            y=np.concatenate(yy);base=np.concatenate(bb);delta=np.concatenate(dd);times=np.array(tt);unique=np.unique(times)
            beta,info=fit(y,base,delta,times,penalty);cut=unique[-min(144,len(unique)//3)];train=times<cut;valid=~train
            ibeta,iinfo=fit(y[train],base[train],delta[train],times[train],penalty)
            prior_prediction=base[valid]+delta[valid]@PRIOR;fitted=base[valid]+delta[valid]@ibeta
            _,ii,cc=np.unique(times[valid],return_inverse=True,return_counts=True)
            ratios=metric_function(y[valid],prior_prediction,(fitted-prior_prediction)[...,None],1/cc[ii])(np.ones(1))[0]
            accept=bool(ratios.mean()<1 and (ratios<1).sum()>=4 and ratios.max()<=1.01)
            support=np.isin(np.arange(289),leads)
            for guard in ps:
                selected=beta if not guard or accept else PRIOR
                change=directions[o]@selected;change[~support]=(directions[o]@PRIOR)[~support]
                ps[guard][o]=b+change
            assert times.max()<o and times[train].max()<cut
            records.append(dict(origin=o,weights=beta.tolist(),last_label=int(times.max()),solver=info,
                inner_weights=ibeta.tolist(),inner_solver=iinfo,inner_ratios=ratios.tolist(),inner_accept=accept,
                inner_train_end=int(times[train].max()),inner_validation_start=int(cut)))
        for guard in ps:rows.append(save(f'joint/penalty{penalty}_guard{guard}',ps[guard],records=records))
    # Fixed equal-weight correction is a transparent complementarity ablation.
    for weights in [np.array([.2,.25,0]),np.array([.2,.125,.125])]:
        name='fixed_'+('_'.join(str(x) for x in weights))
        rows.append(save('joint/'+name,{o:b+directions[o]@weights for o,b in bases.items()},weights=weights.tolist()))
    write(out/'result.json',dict(rows=rows))

if __name__=='__main__':main()
