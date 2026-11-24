"""Joint physical-risk surrogate training, separated from exact FIT selection."""
import sys,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch06'))
import signed_teacher as prior
from common import *
import pandas as pd
import lightgbm as lgb

OUT=Path(__file__).resolve().parent

class JointLoss:
    def __init__(self,y,p,kind):
        self.y=y/1e6;self.p=p/1e6;self.target=self.y-self.p;self.kind=kind
        self.n=len(y);self.epsilon=.01*np.median(self.y);self.ref=scores(y,p);self.ref[:2]/=1e6
        self.a=np.zeros((4,self.n));self.a[0]=1/(self.n*self.ref[0])
        for i,m in enumerate((y>0,y>=3e5,y>=1e6),1):self.a[i,m]=100/(m.sum()*self.y[m]*self.ref[i+1])

    def parts(self,z):
        e=z-self.target;r=np.sqrt(e*e+self.epsilon**2);rms=np.sqrt(np.mean(e*e))
        values=np.insert(self.a@r,1,rms/self.ref[1])
        gradients=np.insert(self.a*(e/r),1,e/(self.n*rms*self.ref[1]),axis=0)
        hessians=np.insert(self.a*(self.epsilon**2/r**3),1,(1/rms-e*e/(self.n*rms**3))/(self.n*self.ref[1]),axis=0)
        if self.kind=='average':w=np.full(5,.2)
        else:
            logits=(values-values.max())/.02;w=np.exp(logits);w/=w.sum()
        g=w@gradients;h=w@hessians
        if self.kind!='average':h+=(w@(gradients*gradients)-g*g)/.02
        return values,w,g,h

    def value(self,z):
        v,_,_,_=self.parts(z)
        if self.kind=='average':return v.mean()*self.n
        high=v.max();return (high+.02*np.log(np.exp((v-high)/.02).sum()))*self.n

    def objective(self,z,data):
        _,_,g,h=self.parts(z)
        assert np.isfinite(g).all() and np.isfinite(h).all() and h.min()>=-1e-12
        return g*self.n,np.maximum(h*self.n,1e-12)

def preflight():
    y=np.geomspace(2e4,7e6,31);p=y*(1+.15*np.sin(np.arange(31)))+15000
    checks={}
    for kind in ('average','worst'):
        f=JointLoss(y,p,kind);z=np.linspace(-.03,.03,len(y));g,h=f.objective(z,None);dg=[];dh=[];step=1e-5
        for i in (0,7,15,23,30):
            e=np.zeros(len(y));e[i]=step
            dg.append(abs((f.value(z+e)-f.value(z-e))/(2*step)-g[i]))
            dh.append(abs((f.value(z+e)-2*f.value(z)+f.value(z-e))/step**2-h[i])/max(1,abs(h[i])))
        assert max(dg)<2e-4 and max(dh)<2e-3
        checks[kind]={'max_gradient_abs_error':max(dg),'max_hessian_relative_error':max(dh)}
    write(OUT/'loss_preflight.json',checks)

def teachers(o,frame,grid,ids,first,kind):
    groups=grid.visible.visible_rows(o);xs=[];ys=[];ps=[]
    for s,rows in groups.items():
        assert s+max(rows)<o
        xs.append(grid.features(s,frame,ids,first,'membership')[rows].reshape(-1,37))
        ys.append(prior.t.truth(s,frame)[rows].ravel());ps.append(prior.t.load_base(s)[rows].ravel())
    x=np.concatenate(xs);y=np.concatenate(ys);p=np.concatenate(ps);loss=JointLoss(y,p,kind)
    model=lgb.train({'objective':loss.objective,'boost_from_average':False,'learning_rate':.04,'num_leaves':7,
        'max_depth':3,'min_data_in_leaf':256,'lambda_l2':20.,'seed':1903,'deterministic':True,'force_col_wise':True,'num_threads':4,'verbosity':-1},
        lgb.Dataset(x,label=loss.target),num_boost_round=60)
    q=grid.features(o,frame,ids,first,'membership').reshape(-1,37);base=prior.t.load_base(o)
    d=np.clip(model.predict(q,num_threads=4).reshape(289,30)*1e6,-.15*base,.15*base)
    head=np.zeros((289,30,5));head[...,0]=d
    folder=OUT/'trained'/kind;folder.mkdir(parents=True,exist_ok=True);(folder/f'{o}.txt').write_text(model.model_to_string(),encoding='utf-8')
    final=model.predict(x,num_threads=4);v,w,_,_=loss.parts(final)
    return head,{'origin':o,'objective':kind,'max_training_label':max(s+max(r) for s,r in groups.items()),'training_points':len(y),
        'epsilon_scaled':float(loss.epsilon),'final_training_surrogate_risk_ratios':v.tolist(),'final_training_risk_weights':w.tolist(),
        'no_current_window_truth':True,'no_new_sunday_access':True,'legacy_Grid_and_Cell_inheritance':True}

def main():
    dest=OUT/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert (OUT/'PREDECLARED.json').exists();preflight()
    spec=importlib.util.spec_from_file_location('jointloss_grid',OUT.parent/'batch16/run.py');grid=importlib.util.module_from_spec(spec);spec.loader.exec_module(grid)
    source=grid.ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert grid.sha(source)=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    ids,first,receipt=grid.mapping(frame);write(OUT/'input_receipt.json',receipt)
    bank={'average':{},'worst':{}};metadata={};saved={}
    for arm in bank:
        metadata[arm]={}
        for o in (861,1150):
            bank[arm][o],metadata[arm][str(o)]=teachers(o,frame,grid,ids,first,arm);saved[f'{o}_{arm}']=bank[arm][o]
    fit={name:prior.fit(frame,d) for name,d in bank.items()};increment=fit['worst']['min_fit_gain_pct']-fit['average']['min_fit_gain_pct']
    eligible=[name for name,j in fit.items() if j['success'] and j['min_fit_gain_pct']>=.1 and (name=='average' or increment>=.01)]
    chosen=max(eligible,key=lambda name:fit[name]['min_fit_gain_pct'],default=None)
    write(dest,{'arms':fit,'worst_increment_pp':increment,'chosen_before1439':chosen,'selection_frozen':True,
        'training':metadata,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'fit_heads.npz',**saved)
    print({name:{'minFIT_gain_pct':v['min_fit_gain_pct'],'fit_success':v['success']} for name,v in fit.items()},flush=True)
    if chosen is None:return
    late,late_meta=teachers(1439,frame,grid,ids,first,chosen);weights=np.array(fit[chosen]['signed_weights']);base={o:prior.t.load_base(o) for o in ORIGINS}
    delta={o:(late if o==1439 else bank[chosen][o])@weights for o in ORIGINS};cases=truth_cases()
    own=comparison(cases,base,{o:base[o]+delta[o] for o in ORIGINS});transfers={}
    for name,directory,key in [('R65','round65_cell30_seven_family_grand_pareto_20261104','causal_selected'),
            ('R81','round81_cell30_eight_phase_harmonic_bayes_20261104','c30_r81_eight_phase_ultra_mae_rmse')]:
        parent={o:prediction(directory,o,key) for o in ORIGINS}
        transfers[name]=comparison(cases,parent,{o:np.maximum(parent[o]+delta[o],1.) for o in ORIGINS})
    gate=bool(own['original_per_window_001pct_gate'] and min(own['pooled']['gain_pct'].values())>0 and
        all(min(r['pooled']['gain_pct'].values())>=-1e-10 and all(min(v['gain_pct'].values())>=-1e-10 for v in r['windows'].values()) for r in transfers.values()))
    write(OUT/'results.json',{'chosen':chosen,'late_teacher':late_meta,'own_parent':own,'transfers':transfers,
        'performance_gate_pass':gate,'late1439_built_or_scored':True,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'predictions.npz',**{str(o):base[o]+delta[o] for o in ORIGINS})
    print('Postfreeze',own['windows']['1439']['gain_pct'],'qualified',gate,flush=True)

if __name__=='__main__':main()
