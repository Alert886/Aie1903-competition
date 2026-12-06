"""Identical strong-parent tree controls, one frozen-history feature ablation."""
import sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'batch07'))
import visible_training as visible
import signed_teacher as prior
from common import ROOT,read,write

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hidden(s):
    path=OUT/'trained'/f'{s}_latent.npz';meta=read(path.with_suffix('.json'))
    assert meta['output_sha256']==sha(path) and meta['input_sha256']==sha(OUT/'inputs'/f'{s}.npz') and meta['backbone_frozen']
    with np.load(path,allow_pickle=False) as f:return f['h'].astype(float)

def projection(o,groups):
    ss=list(groups);h=np.concatenate([hidden(s) for s in ss]);w=np.concatenate([np.full(30,len(groups[s])) for s in ss]).astype(float);w/=w.sum()
    center=w@h;spread=np.maximum(np.sqrt(w@((h-center)**2)),.1);z=(h-center)/spread
    _,singular,vt=np.linalg.svd(np.sqrt(w)[:,None]*z,full_matrices=False);components=vt[:4].copy()
    for row in components:
        if row[np.argmax(abs(row))]<0:row*=-1
    variance=singular[:4]**2;assert variance.min()>1e-12
    def transform(s):return np.clip(((hidden(s)-center)/spread)@components.T/np.sqrt(variance),-30,30).astype(np.float32)
    path=OUT/'local_models'/f'{o}_projection.npz';path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path,h_center=center,h_spread=spread,components=components,variance=variance,training_context_weights=w,training_source_origins=np.array(ss))
    return {s:transform(s) for s in ss+[o]}

def teachers(o,frame,arm,groups,states):
    xx=[];yy=[];pp=[]
    for s,rows in groups.items():
        x=prior.t.features(s,frame)['native21'];extra=np.broadcast_to(states[s][None],(289,30,4)) if arm=='latent' else np.zeros((289,30,4),np.float32)
        xx.append(np.concatenate([x,extra],-1)[rows].reshape(-1,36));yy.append(prior.t.truth(s,frame)[rows].ravel());pp.append(prior.t.load_base(s)[rows].ravel())
    x=np.concatenate(xx);y=np.concatenate(yy);p=np.concatenate(pp);residual=(y-p)/1e6;cap=float(np.clip(np.quantile(abs(y-p)/np.maximum(p,1),.75),.02,.15))
    native=prior.t.features(o,frame)['native21'];extra=np.broadcast_to(states[o][None],(289,30,4)) if arm=='latent' else np.zeros((289,30,4),np.float32)
    query=np.concatenate([native,extra],-1).reshape(-1,36);base=prior.t.load_base(o);heads=[]
    for name,objective,weight in [('mae','regression_l1',np.ones(len(y))),('rmse','regression',np.ones(len(y))),('mape','regression_l1',1/y),('m3','regression_l1',(y>=3e5)/y),('m1','regression_l1',(y>=1e6)/y)]:
        keep=weight>0;weight=weight[keep]/weight[keep].mean()
        model=lgb.train({'objective':objective,'learning_rate':.04,'num_leaves':7,'max_depth':3,'min_data_in_leaf':256,
            'lambda_l2':20.,'seed':1903,'deterministic':True,'force_col_wise':True,'num_threads':4,'verbosity':-1},
            lgb.Dataset(x[keep],label=residual[keep],weight=weight),num_boost_round=60)
        d=model.predict(query,num_threads=4).reshape(289,30)*1e6;heads.append(np.clip(d,-cap*base,cap*base))
        path=OUT/'local_models'/arm/str(o);path.mkdir(parents=True,exist_ok=True);(path/f'{name}.txt').write_text(model.model_to_string(),encoding='utf-8')
    return np.stack(heads,-1),{'origin':o,'arm':arm,'max_training_label':max(s+max(r) for s,r in groups.items()),'unique_training_time_rows':sum(map(len,groups.values())),'cap':cap}

def main():
    if (OUT/'selection.json').exists():raise FileExistsError(OUT/'selection.json')
    assert read(OUT/'TERMINAL.json')['status']=='complete'
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    banks={'matched':{},'latent':{}};packed={};metadata={}
    for o in (861,1150):
        groups=visible.visible_rows(o);states=projection(o,groups)
        for arm in banks:banks[arm][o],metadata[f'{o}_{arm}']=teachers(o,frame,arm,groups,states);packed[f'{o}_{arm}']=banks[arm][o]
    with np.load(OUT.parent/'batch07/fit_heads.npz',allow_pickle=False) as f:
        for o in (861,1150):np.testing.assert_array_equal(banks['matched'][o],f[str(o)])
    fits={a:prior.fit(frame,b) for a,b in banks.items()};inc=fits['latent']['min_fit_gain_pct']-fits['matched']['min_fit_gain_pct']
    eligible=bool(fits['latent']['success'] and fits['latent']['min_fit_gain_pct']>=.1 and inc>=.01)
    np.savez_compressed(OUT/'fit_heads.npz',**packed)
    write(OUT/'selection.json',{'arms':fits,'latent_increment_pp':inc,'eligible_before1439':eligible,'training':metadata,'matched07_bitwise_equal':True,
        'selection_frozen':True,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print({a:v['min_fit_gain_pct'] for a,v in fits.items()},'increment',inc,'eligible',eligible,flush=True)
if __name__=='__main__':main()
