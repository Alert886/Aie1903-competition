"""Official feedback is diagnostic only; no official values are imported by trainers."""
from round20_robust import *
from round19_projected import delta

def main():
    d=Data();aa={o:load(o) for o in ALL};m=pd.read_csv(ROOT/'data/grid273/grid_cell_membership.csv').set_index('grid_id')
    parent=np.array([int(m.loc[g,'cell_id'].split('_')[1])-1 for g in d.columns])
    r16=np.array([132328.9740,569812.2441,362.3076,50.0704,41.8986]);r19=np.array([132675.8214,569185.2127,358.3607,50.0157,42.2379])
    gains=100*(1-r19/r16)
    official=dict(source='http://10.20.30.29:8000/submit',read_date='2026-11-03',track='Grid273',
        round16=dict(file='grid273_FULL_FUSION_ROUND16.csv',id='c1c90bc3-acf8-4dcc-b8c4-a24d59cb7573',time='2026-11-03 00:12:46',metrics=dict(zip(KEYS,r16.tolist()))),
        round19=dict(file='grid273_FULL_FUSION_ROUND19.csv',id='e9385472-c34c-4d80-9808-b6c37ed87e94',time='2026-11-03 14:38:48',metrics=dict(zip(KEYS,r19.tolist()))),
        gain_percent=float(gains.mean()),metric_gains=dict(zip(KEYS,gains.tolist())),metric_wins=int((gains>0).sum()),official_round18_available=False,automatic_submission=False)
    write(OUT/'official_feedback.json',official)
    shifts=[];preds={o:np.load(ROOT.parent/f'round19_active_20261103/delivery/prediction_{o}.npy') for o in ALL}
    for o,a in aa.items():
        b=a['b'];p=preds[o];z=delta(b,a['mape'],'parent',.1,parent)
        shifts.append(dict(origin=o,timestamp=str(d.timestamps[o]),weekday=d.timestamps[o].day_name(),
            target_weekdays=sorted(set(d.timestamps[o:o+289].day_name())),net_shift_percent=float(100*(p.sum()/b.sum()-1)),
            absolute_correction_percent=float(100*abs(p-b).sum()/b.sum()),saturated_fraction=float(np.mean(abs(z)/b>.09999))))
    # Shared block weights preserve duplicated timestamps across original origins.
    totals=np.zeros((2,6,16,30,9))
    for i,o in enumerate(ORIGINS):
        y=d.values[o:o+289];bi=(np.arange(o,o+289)-576)//72
        for model,p in enumerate([aa[o]['b'],preds[o]]):
            e=abs(p-y);values=[np.ones_like(y),e,e*e]
            for mask in [y>0,y>=1e4,y>=1e5]:values += [mask,mask*e/np.maximum(y,1)]
            for j,v in enumerate(values):
                np.add.at(totals[model,i,:,:,j],(bi[:,None],parent[None,:]),v)
    rng=np.random.default_rng(42);samples=[]
    for _ in range(500):
        tw=np.bincount(rng.integers(0,16,16),minlength=16);gw=np.bincount(rng.integers(0,30,30),minlength=30)
        s=np.einsum('mibgj,b,g->mij',totals,tw,gw)
        if (s[...,0]==0).any() or (s[...,3::2]==0).any():continue
        scores=np.stack([s[...,1]/s[...,0],np.sqrt(s[...,2]/s[...,0]),s[...,4]/s[...,3],s[...,6]/s[...,5],s[...,8]/s[...,7]],-1)
        samples.append(100*(1-scores[1]/scores[0]).mean(0))
    samples=np.array(samples)
    uncertainty=dict(method='72-step shared time-block and parent-grid cluster resampling; conditional sensitivity, not a post-selection confidence interval',
        seed=42,attempts=500,valid=len(samples),metric_positive_fraction=dict(zip(KEYS,(samples>0).mean(0).tolist())),
        q10=dict(zip(KEYS,np.quantile(samples,.1,axis=0).tolist())),q90=dict(zip(KEYS,np.quantile(samples,.9,axis=0).tolist())),
        joint_four_and_mean_positive_fraction=float(np.mean(((samples>0).sum(1)>=4)&(samples.mean(1)>0))))
    coverage=np.unique(np.concatenate([np.arange(o,o+289) for o in ORIGINS]))
    write(OUT/'overfit_diagnostics.json',dict(shifts=shifts,bootstrap_sensitivity=uncertainty,
        evaluated_time_rows=6*289,unique_time_rows=len(coverage),unique_days=len(coverage)/288,
        round19_historical_gain_percent=read(ROOT.parent/'round19_active_20261103/selection.json')['selected']['vs_round16']['gain_percent'],
        official_gain_percent=float(gains.mean()),future_labels_used=False,causality='Official aggregate scores cannot identify which grids or timestamps caused the failure.'))
    print('AUDIT20',official['metric_gains'],uncertainty,flush=True)

if __name__=='__main__':main()
