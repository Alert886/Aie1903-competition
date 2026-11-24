"""Common physical actions and fixed FIT selection, never loads1439 truth."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch06'))
import signed_teacher as prior
from common import *
import pandas as pd
HERE11=Path(__file__).resolve().parent

def median(v,w,fallback):
    total=w.sum(0);i=(w.cumsum(0)<.5*total).sum(0).clip(0,len(v)-1)
    return np.where(total>1e-12,np.take_along_axis(v,i[None],axis=0)[0],fallback)

def physical(native,reference):
    levels=native['levels'];support=np.sort(reference[None]+1e6*native['quantiles'].reshape(len(levels),289,30),axis=0)
    mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1.])[:,None,None]
    assert abs(mass.sum()-1)<1e-12
    inverse=mass/np.maximum(support,1.)
    estimates=[np.maximum(reference+1e6*native['median'].reshape(289,30),0.),
               np.maximum(reference+1e6*native['mean'].reshape(289,30),0.),
               *[median(support,inverse*m,reference) for m in (support>0,support>=3e5,support>=1e6)]]
    heads=np.stack(estimates,axis=-1)
    assert heads.shape==(289,30,5) and np.isfinite(heads).all() and heads.min()>=0
    return np.clip(heads-reference[...,None],-.15*reference[...,None],.15*reference[...,None]),int((support<=0).sum())

def main():
    path=HERE11/'selection.json'
    if path.exists():raise FileExistsError(path)
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    arms={};heads={};saved={};standalone={};nonpositive={}
    for estimator in ('tree','pfn'):
        for dim in (32,44):
            name=f'{estimator}{dim}';heads[name]={};standalone[name]={};nonpositive[name]={}
            for o in (861,1150):
                nativepath=HERE11/f'trained_{estimator}'/f'{o}_{dim}.npz'
                if estimator=='pfn':
                    meta=read(nativepath.with_suffix('.json'))
                    assert meta['origin']==o and meta['dimensions']==dim and not meta['future_truth_scored']
                    assert hashlib.sha256(nativepath.read_bytes()).hexdigest()==meta['output_sha256']
                    assert hashlib.sha256((HERE11/'inputs'/f'{o}.npz').read_bytes()).hexdigest()==meta['input_sha256']
                with np.load(nativepath,allow_pickle=False) as n:native={k:n[k].copy() for k in n.files}
                with np.load(HERE11/'inputs'/f'{o}.npz',allow_pickle=False) as packet:p=packet['reference'].copy()
                np.testing.assert_array_equal(p,prior.t.load_base(o))
                d,count=physical(native,p);heads[name][o]=d;nonpositive[name][str(o)]=count;saved[f'{o}_{name}']=d
                y=prior.t.truth(o,frame);base=scores(y,p)
                standalone[name][str(o)]={metric:keyed(100*(1-scores(y,p+d[...,i])/base)) for i,metric in enumerate(METRICS)}
            arms[name]=prior.fit(frame,heads[name]);print('Matched distribution FIT',name,arms[name]['min_fit_gain_pct'],arms[name]['success'],flush=True)
    eligible=[]
    for name,a in arms.items():
        a['matched_estimator_increment_pp']=a['min_fit_gain_pct']-arms['tree'+name[-2:]]['min_fit_gain_pct'] if name.startswith('pfn') else None
        a['eligible']=bool(a['success'] and a['min_fit_gain_pct']>=.1 and (name.startswith('tree') or a['matched_estimator_increment_pp']>=.01))
        if a['eligible']:eligible.append(name)
    chosen=max(eligible,key=lambda n:arms[n]['min_fit_gain_pct'],default=None)
    result={'arms':arms,'chosen_before1439':chosen,'selection_frozen':True,'standalone_fit_gains':standalone,
        'nonpositive_synthetic_support_points':nonpositive,'support_is_not_true_labels':True,'late1439_built_or_scored':False,
        'accepted_upgrade':False,'official_submission':False,'new_gpu_fits':4,'new_tree_control_models':88}
    write(path,result);np.savez_compressed(HERE11/'fit_heads.npz',**saved)
    print('Frozen chosen distribution recipe:',chosen,flush=True)

if __name__=='__main__':main()
