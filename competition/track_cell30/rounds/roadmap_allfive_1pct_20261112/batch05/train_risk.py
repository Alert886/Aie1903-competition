"""Forward residual teachers with matched/native21 feature controls."""
import sys,platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch01'))
from common import *
import pandas as pd
import lightgbm as lgb
import scipy
from scipy.optimize import minimize

OUT=Path(__file__).resolve().parent
CACHE=Path(r'C:\Users\poror\AppData\Local\Temp\aie1903-substantial-replay-20261112\extracted')
METHODS=('raw_risk','log_joint','raw_long','raw_risk_absolute')
LEVELS=np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99])
MASS=np.diff(np.r_[0,(LEVELS[:-1]+LEVELS[1:])/2,1.])[:,None,None]
FIT=(861,1150)

def past(origin):
    chosen=[]
    for s in reversed((336,625,861,1150)):
        if s+289<=origin and all(not(max(s,t)<min(s+289,t+289)) for t in chosen):chosen.append(s)
    assert chosen and all(s+289<=origin for s in chosen)
    return sorted(chosen)

def load_base(o):
    p=np.load(CACHE/f'origins/{o}/expected_prediction.npy',allow_pickle=False)
    assert p.shape==(289,30) and np.isfinite(p).all() and (p>0).all()
    return p

def features(o,frame):
    p=load_base(o);scale=np.maximum(p,5e4)
    r65=prediction('round65_cell30_seven_family_grand_pareto_20261104',o,'causal_selected')
    r81=prediction('round81_cell30_eight_phase_harmonic_bayes_20261104',o,'c30_r81_eight_phase_ultra_mae_rmse')
    times=pd.to_datetime(frame.index[o-290:o-290+289]);phi=np.asarray((times.hour*60+times.minute)*2*np.pi/1440)[:,None]
    common=[np.log1p(p),(r65-p)/scale,(r81-p)/scale,
            *[np.broadcast_to(f(phi),p.shape) for f in (np.sin,np.cos)],
            *[np.broadcast_to(f(2*phi),p.shape) for f in (np.sin,np.cos)],np.broadcast_to(np.arange(289)[:,None]/288,p.shape)]
    native=[]
    for name in METHODS:
        q=np.load(CACHE/f'origins/{o}/{name}_quantiles.npy',allow_pickle=False)
        qr=np.load(CACHE/f'origins/{o}/{"log_reference_quantiles" if name=="log_joint" else "raw_reference_quantiles"}.npy',allow_pickle=False)
        native.extend([(q[10]-qr[10])/scale,np.sum(MASS*(q-qr),axis=0)/scale,(q[19]-q[1])/scale,
                       np.sum(MASS*(q>=3e5),axis=0),np.sum(MASS*(q>=1e6),axis=0),np.sum(MASS*(q>=3e6),axis=0)])
    arrays={'matched':np.stack(common,-1),'native21':np.stack(common+native,-1)}
    return {k:np.clip(v,-30,30).astype(np.float32) for k,v in arrays.items()}

def truth(o,frame):
    y=frame.iloc[o-290:o-290+289].to_numpy(float)
    assert y.shape==(289,30) and (y>0).all()
    return y

def teachers(o,frame,arm):
    prior=past(o);x=np.concatenate([features(s,frame)[arm].reshape(-1,8 if arm=='matched' else 32) for s in prior])
    y=np.concatenate([truth(s,frame).ravel() for s in prior]);p=np.concatenate([load_base(s).ravel() for s in prior])
    residual=(y-p)/1e6;cap=float(np.clip(np.quantile(abs(y-p)/np.maximum(p,1),.75),.02,.15))
    now=features(o,frame)[arm];target=now.reshape(-1,now.shape[-1]);base=load_base(o);heads=[]
    options=[('mae','regression_l1',np.ones(len(y))),('rmse','regression',np.ones(len(y))),
             ('mape','regression_l1',1/y),('m3','regression_l1',(y>=3e5)/y),('m1','regression_l1',(y>=1e6)/y)]
    for name,objective,weight in options:
        keep=weight>0;weight=weight[keep]/weight[keep].mean()
        fit=lgb.train({'objective':objective,'learning_rate':.04,'num_leaves':7,'max_depth':3,'min_data_in_leaf':256,
            'lambda_l2':20.,'seed':1903,'deterministic':True,'force_col_wise':True,'num_threads':4,'verbosity':-1},
            lgb.Dataset(x[keep],label=residual[keep],weight=weight),num_boost_round=60)
        delta=fit.predict(target,num_threads=4).reshape(289,30)*1e6
        heads.append(np.clip(delta,-cap*base,cap*base))
        folder=OUT/'trained'/str(o)/arm;folder.mkdir(parents=True,exist_ok=True)
        (folder/(name+'.txt')).write_text(fit.model_to_string(),encoding='utf-8')
    meta={'origin':o,'past_origins':prior,'max_training_label':max(prior)+288,'cap_fraction':cap,'feature_count':now.shape[-1],
          'training_points':len(y),'sunday_labels':False,'legacy_parent_inheritance':True}
    assert meta['max_training_label']<o
    return np.stack(heads,-1),meta

class Risk:
    def __init__(self,y,p,d):
        self.y=y.ravel();self.p=p.ravel();self.d=d.reshape(-1,5);self.ref=scores(y,p)
        n=len(self.y);a=np.zeros((4,n));a[0]=1/(n*self.ref[0])
        for i,mask in enumerate((self.y>0,self.y>=3e5,self.y>=1e6),1):a[i,mask]=100/(mask.sum()*self.y[mask]*self.ref[i+1])
        self.a=a
    def evaluate(self,w):
        e=self.p+self.d@w-self.y;rms=np.sqrt(np.mean(e*e));v=np.insert(self.a@abs(e),1,rms/self.ref[1])-1
        jac=np.insert((self.a*np.sign(e))@self.d,1,e@self.d/(len(e)*rms*self.ref[1]),axis=0)
        return v,jac

def fit_blend(frame,bank):
    risks=[Risk(truth(o,frame),load_base(o),bank[o]) for o in FIT]
    def objective(v):return -v[-1]+1e-4*(v[:-1]@v[:-1])
    def gradient(v):return np.r_[2e-4*v[:-1],-1.]
    def constraints(v):return np.r_[1-v[:-1].sum(),*[-r.evaluate(v[:-1])[0]-v[-1] for r in risks]]
    def jac(v):return np.vstack([np.r_[-np.ones(5),0.],*[np.c_[-r.evaluate(v[:-1])[1],-np.ones(5)] for r in risks]])
    fit=minimize(objective,np.zeros(6),jac=gradient,method='SLSQP',bounds=[(0,1)]*5+[(0,.1)],
        constraints={'type':'ineq','fun':constraints,'jac':jac},options={'maxiter':250,'ftol':1e-11})
    minimum=float(min(-r.evaluate(fit.x[:-1])[0].max() for r in risks))*100
    violation=float(max(0,-constraints(fit.x).min()))
    return {'weights':fit.x[:-1].tolist(),'success':bool(fit.success and violation<=1e-8),'status':str(fit.message),
            'iterations':int(fit.nit),'violation':violation,'min_fit_gain_pct':minimum,
            'fit_gains_pct':{str(o):keyed(-100*r.evaluate(fit.x[:-1])[0]) for o,r in zip(FIT,risks)}}

def main():
    output=OUT/'fit_results.json'
    if output.exists():raise FileExistsError(output)
    assert (OUT/'PREDECLARED.json').exists()
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    results={};banks={};packed={};meta={}
    for arm in ('matched','native21'):
        banks[arm]={};meta[arm]={}
        for o in FIT:
            banks[arm][o],meta[arm][str(o)]=teachers(o,frame,arm);packed[f'{o}_{arm}']=banks[arm][o]
            print('Forward teacher completed',arm,o,'past',meta[arm][str(o)]['past_origins'],flush=True)
        results[arm]=fit_blend(frame,banks[arm]);print('FIT',arm,results[arm],flush=True)
    eligible=[a for a,v in results.items() if v['success'] and v['min_fit_gain_pct']>=.1]
    chosen=max(eligible,key=lambda a:results[a]['min_fit_gain_pct'],default=None)
    incremental=results['native21']['min_fit_gain_pct']-results['matched']['min_fit_gain_pct']
    if chosen=='native21' and incremental<.01:chosen=None
    result={'arms':results,'chosen_before_1439':chosen,'native_increment_pp':incremental,'teacher_training':meta,
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'lightgbm':lgb.__version__},
        'late1439_built_or_scored':False,'accepted_upgrades':0,'official_submissions':0}
    write(output,result);np.savez_compressed(OUT/'fit_heads.npz',**packed)
    print('Frozen choice before1439:',chosen,flush=True)

if __name__=='__main__':main()
