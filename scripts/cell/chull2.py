import numpy as np, pandas as pd
from scipy.optimize import minimize
exec(open('/home/claude/c/cbank.py').read())
def lc(f): d=pd.read_csv(f); return d.iloc[:,1:].to_numpy(float)
U='/mnt/user-data/uploads/AIE1903/'
OFF2=dict(OFF); PP={k:SF[k] for k in OFF if k in SF.files and k not in ('RelativeHunter','Mask1mHunter')}
add={'CAND2':('/home/claude/c/cell30_CAND2_C7T23_WEEKEND020_M6MILD_20261120.csv',[416970.2545,861461.4860,32.8945,29.8254,25.6364]),
 'CAND3':('/home/claude/c/cell30_CAND3_NO_PEAK_SHRINK_HALF_WKLOW_20261121.csv',[416210.8149,858737.7609,33.1366,30.0800,25.4876]),
 'RMSE_AFFINE':(U+'relay/dl/CELL30_RMSE_AFFINE_L1_2_RESEARCH_20261119.csv',[433588.7659,842049.1865,50.3111,32.5896,25.1008]),
 'RMSE_CONVEX':(U+'relay/dl/CELL30_RMSE_CONVEX_FEEDBACK_RESEARCH_20261119.csv',[435291.1934,849464.9674,49.0094,32.2046,25.3183]),
 'MAE_SECOND_C2MIX':('/home/claude/c/cell30_MAE_SECOND_CHRONOS2_MIX_20261120.csv',[418278.1007,854234.6903,34.6305,30.5770,25.5011]),
 'CLOCK_EQUAL5':(U+'数据竞赛/track_cell30/rounds/peak_stability_20261115/exports/cell30_CLOCK_COST_EQUAL5_RESEARCH_20261115.csv',[420408.9425,858712.1999,35.8560,30.8588,25.5012]),
 'BATCH30':(U+'数据竞赛/cell30_BATCH30_DEPLOYMENT_RESEARCH_20261112.csv',[419994.9524,856876.5884,35.8874,30.8464,25.7120]),
 'TRIAL23':(U+'数据竞赛/track_cell30/rounds/trial23_research_export_20261112/cell30_TRIAL23_REGULARIZED_RESEARCH_1728_20261112.csv',[420862.7013,864424.1758,33.6538,30.0649,25.4952]),
 'MAPE_HUNTER_WK':('/home/claude/c/cell30_MAPE300K_HUNTER_WEEKEND_SHAPE_20261120.csv',[432591.3745,888625.6269,31.6461,29.0709,27.6514])}
for k,(f,s) in add.items(): PP[k]=lc(f); OFF2[k]=s
names=list(PP); n=len(names); S=np.array([OFF2[k] for k in names]); mse=S[:,1]**2
D=np.array([[np.mean((PP[a]-PP[b])**2) for b in names] for a in names]); G=(mse[:,None]+mse[None,:]-D)/2
ev=np.linalg.eigvalsh(G); print('Gram min eig (should be >=~0, sanity of official RMSEs vs files):',ev.min()/ev.max())
C7=np.array(OFF2['Clean7']); ANT=np.array([418158.3419,841184.0609,32.3860,29.5148,26.1987])
def sc(w): s=w@S; s[1]=np.sqrt(max(w@G@w,0)); return s
def opt(obj, cons_fn, seeds=40):
    best=None
    for s in range(seeds):
        x0=np.random.default_rng(s).dirichlet(np.ones(n)) if s else W0
        r=minimize(obj,x0,constraints=[{'type':'eq','fun':lambda w:w.sum()-1},{'type':'ineq','fun':cons_fn}],bounds=[(0,1)]*n,method='SLSQP',options={'maxiter':1000})
        if r.success and (best is None or r.fun<best.fun): best=r
    return best
def show(tag,w):
    print('\n'+tag); [print('   %.3f %s'%(v,k)) for k,v in sorted(zip(names,w),key=lambda z:-z[1]) if v>2e-3]
    s=sc(w); print('   guaranteed scores',np.round(s,4)); print('   vs Clean7 %',np.round((1-s/C7)*100,3),' | beats Anthropic file on:',[m for m,b in zip(['MAE','RMSE*','MAPE','M3','M6'],s<ANT) if b])
# A: balanced max-min vs Clean7
r=None; best=None
for s in range(40):
    x0=np.r_[np.random.default_rng(s).dirichlet(np.ones(n)),0]
    rr=minimize(lambda x:-x[-1],x0,constraints=[{'type':'eq','fun':lambda x:x[:-1].sum()-1}]+[{'type':'ineq','fun':lambda x,m=m:(1-sc(x[:-1])[m]/C7[m])*100-x[-1]} for m in range(5)],bounds=[(0,1)]*n+[(-50,50)],method='SLSQP',options={'maxiter':1000})
    if rr.success and (best is None or rr.x[-1]>best.x[-1]): best=rr
show('A balanced max-min vs Clean7 (min gain %.3f%%)'%best.x[-1],best.x[:-1]); np.save('h2_A.npy',best.x[:-1])
W0=None
# B: min RMSE s.t. MAE, MAPE, M3, M6 no worse than CAND4 guarantees
w4=np.zeros(n); w4[names.index('CAND3')]=0.8612; w4[names.index('CAND2')]=0.1388; s4=sc(w4); W0=w4
b=opt(lambda w:w@G@w/1e12, lambda w:(s4[[0,2,3,4]]*(1+1e-6)-(w@S)[[0,2,3,4]])/s4[[0,2,3,4]]); show('B min RMSE keeping MAE/MAPE/M3/M6 <= CAND4 guarantees',b.x); np.save('h2_B.npy',b.x)
# C: try to beat Anthropic file on as many: min RMSE s.t. MAE<=ANT, MAPE<=ANT, M3<=ANT, M6<=ANT
c=opt(lambda w:w@G@w/1e12, lambda w:(ANT[[0,2,3,4]]-(w@S)[[0,2,3,4]])/ANT[[0,2,3,4]])
if c is not None: show('C min RMSE s.t. MAE/MAPE/M3/M6 beat Anthropic 00:32 file',c.x)
else: print('\nC infeasible')
np.save('h2_names.npy',np.array(names))
