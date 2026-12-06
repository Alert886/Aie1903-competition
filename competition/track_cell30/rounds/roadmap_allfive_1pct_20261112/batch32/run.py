import sys,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'batch07'))
import visible_training as visible
import signed_teacher as prior
from common import ROOT,read,write
spec=importlib.util.spec_from_file_location('crosscell32_loss',OUT.parent/'batch22/run.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)

def teachers(o,frame):
    groups=visible.visible_rows(o);ys=[];ps=[]
    for s,rows in groups.items():
        assert s+max(rows)<o;ys.append(prior.t.truth(s,frame)[rows]);ps.append(prior.t.load_base(s)[rows])
    y=np.concatenate(ys);p=np.concatenate(ps);query=prior.t.load_base(o);d=np.zeros((289,30,5));records=[]
    for j in range(30):
        indices=[j]+[k for k in range(30) if k!=j];raw=p[:,indices];qraw=query[:,indices]
        center=raw.mean(0);spread=np.maximum(raw.std(0),1);x=np.c_[np.ones(len(y)),(raw-center)/spread];q=np.c_[np.ones(289),(qraw-center)/spread]
        scale=float(p[:,j].mean());target=(y[:,j]-p[:,j])/scale;epsilon=float(.01*np.median(y[:,j])/scale)
        weights=[np.ones(len(y)),np.ones(len(y)),1/y[:,j],(y[:,j]>=3e5)/y[:,j],(y[:,j]>=1e6)/y[:,j]];models=[]
        for k,w in enumerate(weights):
            keep=w>0
            if keep.sum()<20:models.append({'skipped_insufficient_supported_rows':True,'count':int(keep.sum())});continue
            weight=w[keep]/w[keep].mean();kind='rmse' if k==1 else 'absolute'
            objective=lambda beta:old.loss(beta,x[keep],target[keep],weight,kind,epsilon)
            fit=minimize(objective,np.zeros(31),method='L-BFGS-B',jac=True,options={'maxiter':250,'gtol':1e-7,'ftol':1e-12})
            beta=fit.x.copy();gradient=float(np.max(abs(objective(beta)[1])));before=gradient;polish=0
            if fit.success and gradient>1e-5:
                candidate=beta-np.linalg.solve(old.hessian(beta,x[keep],target[keep],weight,kind,epsilon),objective(beta)[1])
                assert objective(candidate)[0]<=objective(beta)[0]+1e-12
                beta=candidate;gradient=float(np.max(abs(objective(beta)[1])));polish=1
            record={'coefficients':beta.tolist(),'optimizer_success':bool(fit.success),'iterations':int(fit.nit),'message':str(fit.message),
                'maximum_abs_gradient':gradient,'gradient_before_polish':before,'one_newton_steps':polish,'training_rows':int(keep.sum()),'kind':kind,
                'objective':float(objective(beta)[0])}
            if not (fit.success and np.isfinite(beta).all() and gradient<=1e-5):
                write(OUT/'ABORTED.json',{'origin':o,'cell':j,'risk':k,'optimizer_record':record,'FIT_scored':False,'no_retry':True});raise RuntimeError('Declared convergence rule failed, seeABORTED.json')
            d[:,j,k]=np.clip((q@beta)*scale,-.15*query[:,j],.15*query[:,j]);models.append(record)
        records.append({'cell':j,'forecast_column_indices':indices,'input_center':center.tolist(),'input_std':spread.tolist(),'target_scale':scale,'epsilon':epsilon,'models':models})
    folder=OUT/'trained';folder.mkdir(exist_ok=True)
    write(folder/f'{o}.json',{'origin':o,'source_origins':list(groups),'max_training_label':max(s+max(r) for s,r in groups.items()),
        'unique_training_time_rows':len(y),'only_forecasts_used_as_features':True,'no_new_sunday_access':True,'cells':records})
    return d

def main():
    if (OUT/'selection.json').exists() or (OUT/'ABORTED.json').exists():raise FileExistsError('Already attempted fixed32recipe')
    source=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv';assert hashlib.sha256(source.read_bytes()).hexdigest()=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    bank={o:teachers(o,frame) for o in (861,1150)};np.savez_compressed(OUT/'fit_heads.npz',**{str(o):d for o,d in bank.items()})
    fit=prior.fit(frame,bank);control=read(OUT.parent/'batch22/selection.json')['arms']['own_only'];increment=fit['min_fit_gain_pct']-control['min_fit_gain_pct']
    eligible=bool(fit['success'] and fit['min_fit_gain_pct']>=.1 and increment>=.01)
    write(OUT/'selection.json',{'cross_cell':fit,'frozen22_own_only':control,'cross_cell_increment_pp':increment,
        'eligible_before1439':eligible,'selection_frozen':True,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print({'cross_cell_minFIT':fit['min_fit_gain_pct'],'control_minFIT':control['min_fit_gain_pct'],'increment_pp':increment,'eligible_before1439':eligible},flush=True)
if __name__=='__main__':main()
