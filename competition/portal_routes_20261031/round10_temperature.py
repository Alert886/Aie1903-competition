"""Targeted decoder calibration after the first gate reached its bias boundary."""
from round10_joint_tail import blend
from round10_toto_tail import *
from scipy.special import expit

def main():
    d=Data();aa={o:load(o) for o in ALL};pars={o:parameters(aa[o]['q'],'positive_fit') for o in ALL}
    lstm={o:np.load(OUT/'floor_ensemble'/f'prediction_{o}.npy') for o in ALL};refs=[evaluate(d,o,aa[o]['m']) for o in ORIGINS]
    configs=[dict(low=t,high=t,bias=b,up=u,down=v) for t,b,u,v in itertools.product([1.5,1.75,2,2.5],[.5,.75,1,1.5],[.25,.5],[.1,.25])]
    configs += [dict(low=l,high=h,bias=b,up=u,down=v) for l,h,b,u,v in itertools.product([1.5,2,2.5],[1,1.5,2],[.5,1],[.25,.5],[.1,.25]) if l!=h]
    rows=[]
    def predict(o,cfg):
        mu,sd=pars[o];temp=cfg['low']+(cfg['high']-cfg['low'])*expit((mu-np.log(1e4))/2)
        t=decide(mu,sd*temp,1,cfg['bias']);return blend(lstm[o],t,cfg['up'],cfg['down'])
    for cfg in configs:
        scores=[evaluate(d,o,predict(o,cfg)) for o in ORIGINS];c=compare(scores,refs)
        rows.append(dict(config=cfg,mean_mape=float(np.mean([s['MAPE'] for s in scores])),comparison=c,scores=scores,all_five=c['metric_wins']==5 and qualifies(c,6)))
    eligible=[r for r in rows if r['all_five']];best=min(eligible,key=lambda r:r['mean_mape']);aggressive=min(rows,key=lambda r:r['mean_mape'])
    folder=OUT/'temperature';folder.mkdir(exist_ok=True)
    for label,row in [('guarded',best),('aggressive',aggressive)]:
        target=folder/label;target.mkdir(exist_ok=True)
        for o in ALL:np.save(target/f'prediction_{o}.npy',predict(o,row['config']))
    write(folder/'result.json',dict(rows=rows,best=best,aggressive=aggressive,source=sha(__file__),exposed_history=True,followup='bias-boundary and predicted-level conditional dispersion'))
    print('TEMPERATURE10',best,flush=True);print('TEMP_AGGRESSIVE10',aggressive['config'],aggressive['mean_mape'],flush=True)

if __name__=='__main__':main()
