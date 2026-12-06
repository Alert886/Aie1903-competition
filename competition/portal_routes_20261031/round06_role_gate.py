"""Predicted-level expert roles; no truth-conditioned routing at inference."""
from scipy.optimize import minimize_scalar
from round05_fusion import metric_function
from round06_joint import NAMES
from round06_protocol import *

def gates(b):
    low=1/(1+(b/THRESHOLDS[1])**2)
    high=1/(1+(THRESHOLDS[0]/np.maximum(b,1))**2)
    return low,high

def main():
    register();out=OUT/'roles';out.mkdir(exist_ok=True);d=Data()
    reg=dict(source=sha(__file__),members=NAMES,smooth_gate_power=2,budget=.45,
        roles='pure below high threshold; foundation above low threshold; prediction-conditioned only',
        arms=['attenuate','redistribute','reversed_control'],scalar_fit='past-only, penalty=.001, max total coefficient budget=1',
        selection_note='Follow-up motivated by exposed historical metric tradeoffs; not a preregistered blind experiment.')
    path=out/'registration.json'
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    bases={o:baseline(o) for o in ORIGINS};ps={k:{} for k in reg['arms']};weights={}
    for o,b in bases.items():
        directions=[(np.load(OUT/name/f'prediction_{o}.npy')-b)/w for name,w in zip(NAMES,[.2,.25,.25])]
        neural=directions[0];foundation=(directions[1]+directions[2])/2;low,high=gates(b)
        wp=.2*low;wf=.25*high;normalizer=.45/(wp+wf)
        ps['attenuate'][o]=b+wp*neural+wf*foundation
        ps['redistribute'][o]=b+normalizer*(wp*neural+wf*foundation)
        ps['reversed_control'][o]=b+.2*(1-low)*neural+.25*(1-high)*foundation
        weights[o]=dict(pure_min=float((wp*normalizer).min()),pure_max=float((wp*normalizer).max()),
            foundation_min=float((wf*normalizer).min()),foundation_max=float((wf*normalizer).max()))
    rows=[save('roles/'+name,ps[name],weights=weights,promotable=name!='reversed_control') for name in reg['arms']]
    # One scalar is lower capacity than fitting three separate expert coefficients.
    for parent in ['attenuate','redistribute']:
        outputs={False:{},True:{}};records=[]
        for o,b in bases.items():
            yy=[];bb=[];dd=[];tt=[]
            for s in ORIGINS:
                if s>=o:continue
                n=min(289,o-s);yy.append(d.values[s:s+n]);bb.append(bases[s][:n]);dd.append(ps[parent][s][:n]-bases[s][:n]);tt.extend(range(s,s+n))
            if not tt:
                for guard in outputs:outputs[guard][o]=ps[parent][o]
                records.append(dict(origin=o,alpha=1.,guard_alpha=1.,last_label=None));continue
            y=np.concatenate(yy);base=np.concatenate(bb);delta=np.concatenate(dd);times=np.array(tt);unique=np.unique(times)
            def fit(mask):
                _,ix,count=np.unique(times[mask],return_inverse=True,return_counts=True)
                measure=metric_function(y[mask],base[mask],delta[mask,...,None],1/count[ix])
                def objective(a):return measure(np.array([a]))[0].mean()+.001*(a-1)**2
                sol=minimize_scalar(objective,bounds=(0,1/.45),method='bounded',options=dict(xatol=1e-7))
                valid=sol.success and np.isfinite(sol.fun) and sol.fun<=objective(1)+1e-8 and measure(np.array([sol.x]))[0].max()<=1.01
                return float(sol.x) if valid else 1.,dict(success=bool(sol.success),accepted=bool(valid),objective=float(sol.fun))
            alpha,solver=fit(np.ones(len(times),bool));cut=unique[-min(144,len(unique)//3)];train=times<cut;valid=~train;inner,inner_info=fit(train)
            _,ix,count=np.unique(times[valid],return_inverse=True,return_counts=True)
            ratios=metric_function(y[valid],base[valid]+delta[valid],(delta[valid]*(inner-1))[...,None],1/count[ix])(np.ones(1))[0]
            accepted=bool(ratios.mean()<1 and (ratios<1).sum()>=4 and ratios.max()<=1.01)
            for guard in outputs:
                amount=alpha if not guard or accepted else 1.
                outputs[guard][o]=b+amount*(ps[parent][o]-b)
            records.append(dict(origin=o,alpha=alpha,guard_alpha=alpha if accepted else 1.,last_label=int(times.max()),
                inner_train_end=int(times[train].max()),inner_validation_start=int(cut),inner_ratios=ratios.tolist(),solver=solver,inner_solver=inner_info))
            assert times.max()<o and times[train].max()<cut
        for guard in outputs:rows.append(save(f'roles/{parent}_scalar_guard{guard}',outputs[guard],records=records,promotable=True))
    write(out/'result.json',dict(rows=rows))

if __name__=='__main__':main()
