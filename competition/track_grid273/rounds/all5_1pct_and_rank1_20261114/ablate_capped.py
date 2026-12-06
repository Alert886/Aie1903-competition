"""Three frozen objectives, shared bounded experts; reused windows, not blind."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from solve_native import score,Risk

P=Path(__file__).resolve().parent
CORE=np.array([0,1,3,4]); H=289
PROFILES={'joint':CORE,'absolute':np.array([0,1]),'masked':np.array([3,4])}

def main():
    y=pd.read_csv(P/'inputs/weekday_train.csv').iloc[:,1:].to_numpy(float)
    ta=np.load(P/'inputs/teammate_aligned.npz');q=np.load(P/'native_mixture.npz')
    g1=np.load(P/'g1_g2_trained.npz');g4=np.load(P/'g4_heavy_itrans.npz')
    joint=np.load(P/'joint_predictions.npz'); hd=np.load(P/'inputs/heads.npz')
    origins=[861,1150,1439,1728];banks={}; ne=12;n=4*ne
    config={'cap':2.2,'reference':'V12 exact official MAPE 175.8204',
            'official_mape_bound':2.2*175.8204+1.2*100,
            'profiles':{k:v.tolist() for k,v in PROFILES.items()},'fit':[861,1150],
            'audit':1439,'audit_previously_exposed':True,
            'specialist_relaxation':'absolute/masked allow 2% losses in complementary fit metrics; do not qualify as all-core gains',
            'purpose':'ablate absolute versus masked correction and shared capped blend; no audit-based retuning'}
    (P/'capped_plan.json').write_text(json.dumps(config,indent=2))
    for o in origins:
        original=ta[f'{o}_GPU1'].astype(float);cap=2.2*ta[f'{o}_V12'];b=np.minimum(original,cap)
        es=[q[f'q50_{o}'],q[f'mean_{o}'],q[f'b10000_{o}'],q[f'b100000_{o}'],
            .5*g1[f'ch2_asinh20k_{o}'][10]+.5*g1[f'ch2_pow25_{o}'][10],g4[f'g4_l1_{o}'],g4[f'g4_l2_{o}'],ta[f'{o}_V12'],
            joint[f'head_balanced_{o}'],joint[f'head_mask_priority_{o}'],hd[f'fwd_{o}_median_head'],hd[f'fwd_{o}_mean_head']]
        es=np.maximum(np.minimum(np.stack(es,-1),cap[...,None]),0)
        lb=np.log10(original+1);s=expit((lb[...,None]-np.array([4.,5.,6.]))/.18)
        gates=np.stack([1-s[...,0],s[...,0]-s[...,1],s[...,1]-s[...,2],s[...,2]],-1)
        d=(gates[...,None]*(es-b[...,None])[...,None,:]).reshape(H,273,n)
        banks[o]=(b,d)
    truth=lambda o:y[o-290:o-290+H]
    rs=[Risk(truth(o),*banks[o]) for o in [861,1150]]
    for r,o in zip(rs,[861,1150]):r.baseline=score(truth(o),ta[f'{o}_GPU1'])
    pool=Risk(np.concatenate([truth(o) for o in [861,1150]]),np.concatenate([banks[o][0] for o in [861,1150]]),np.concatenate([banks[o][1] for o in [861,1150]]))
    pool.baseline=score(np.concatenate([truth(o) for o in [861,1150]]),np.concatenate([ta[f'{o}_GPU1'] for o in [861,1150]]))
    official=np.array([127890.4981,553327.6034,512.4291,49.413,41.5171])
    target=np.array([126106.791822,547794.327366,507.304809,43.532181,39.5216])
    needs=1-target/official
    row=np.zeros((4,n))
    for j in range(4):row[j,j*ne:(j+1)*ne]=1
    frozen={};solver={}
    for profile,focus in PROFILES.items():
        def obj(x):
            w=x[:-1];g,j=pool.value_grad(w)
            return -x[-1]-.02*g[focus].mean()+.001*(w@w),np.r_[-.02*j[focus].mean(0)+.002*w,-1]
        def con(x):
            w=x[:-1];g,j=pool.value_grad(w)
            vals=[g[focus]-needs[focus]*x[-1],1-row@w]
            jacs=[np.column_stack([j[focus],-needs[focus]]),np.column_stack([-row,np.zeros(4)])]
            for r in rs:
                gg,jj=r.value_grad(w);rail=np.zeros(4)
                if profile=='absolute':rail[2:]=.02
                elif profile=='masked':rail[:2]=.02
                vals.append(gg[CORE]+rail);jacs.append(np.column_stack([jj[CORE],np.zeros(4)]))
            return np.concatenate(vals),np.vstack(jacs)
        res=minimize(obj,np.r_[np.full(n,.02),0.],jac=True,method='SLSQP',bounds=[(0,1)]*n+[(-1,5)],
                     constraints=[{'type':'ineq','fun':lambda x:con(x)[0],'jac':lambda x:con(x)[1]}],options={'ftol':1e-9,'maxiter':500})
        violation=float(con(res.x)[0].min());info={'success':bool(res.success),'message':str(res.message),'min_constraint':violation,'target_progress_fit':float(res.x[-1])}
        solver[profile]=info;print(profile,info,flush=True)
        if res.success and violation>=-1e-7:frozen[profile]=res.x[:-1]
    (P/'capped_frozen.json').write_text(json.dumps({'config':config,'solver':solver,'weights':{k:v.tolist() for k,v in frozen.items()}},indent=2))
    results={};allpred={}
    for profile,w in frozen.items():
        pred={o:np.maximum(banks[o][0]+banks[o][1]@w,0) for o in origins}
        for o,p in pred.items():
            assert np.all(p<=2.2*ta[f'{o}_V12']+1e-6)
            allpred[f'{profile}_{o}']=p
        rows={}
        for o in origins[:-1]:
            m=score(truth(o),pred[o]);mb=score(truth(o),ta[f'{o}_GPU1'])
            rows[str(o)]={'metrics':m.tolist(),'gain_gpu1_pct':(100*(1-m/mb)).tolist()}
        yy=np.concatenate([truth(o) for o in origins[:-1]]);pp=np.concatenate([pred[o] for o in origins[:-1]]);bb=np.concatenate([ta[f'{o}_GPU1'] for o in origins[:-1]])
        m=score(yy,pp);mb=score(yy,bb)
        rows['pooled']={'metrics':m.tolist(),'gain_gpu1_pct':(100*(1-m/mb)).tolist()}
        rows['heuristic_official_estimate_not_score']=(official*m/mb).tolist()
        results[profile]=rows;print(profile,json.dumps(rows),flush=True)
    np.savez_compressed(P/'capped_predictions.npz',**allpred)
    (P/'capped_result.json').write_text(json.dumps({'config':config,'solver':solver,'candidates':results},indent=2));print('DONE',flush=True)

if __name__=='__main__':main()
