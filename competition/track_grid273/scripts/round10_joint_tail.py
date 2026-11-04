"""Jointly select the support-aware Toto decoder and asymmetric specialist gate.

The best standalone decoder need not be the best complementary decoder.
All scores here are exposed historical backtests, not official test scores.
"""
from round10_toto_tail import *

def blend(m,t,up,down):
    lm=np.log(m.clip(1));lt=np.log(t);weight=np.where(t>m,up,down)
    return np.exp(lm+weight*(lt-lm))

def main():
    d=Data();aa={o:load(o) for o in ALL};pars={o:parameters(aa[o]['q'],'positive_fit') for o in ALL}
    refs=[evaluate(d,o,aa[o]['m']) for o in ORIGINS];rows=[]
    for scale,bias in itertools.product([1,1.25,1.5,1.75,2],[0,.25,.5]):
        tails={o:decide(*pars[o],scale,bias) for o in ALL}
        for up,down in itertools.product([.1,.25,.5],[.1,.25,.5]):
            cfg=dict(scale=scale,bias=bias,up=up,down=down)
            scores=[evaluate(d,o,blend(aa[o]['m'],tails[o],up,down)) for o in ORIGINS];c=compare(scores,refs)
            mape=np.array([s['MAPE'] for s in scores]);reference_mape=np.array([r['MAPE'] for r in refs])
            rows.append(dict(config=cfg,mean_mape=float(mape.mean()),mape_fold_wins=int((mape<reference_mape).sum()),comparison=c,scores=scores,
                all_five=c['metric_wins']==5 and c['fold_wins']>3,guarded=qualifies(c,6)))
    best=min([r for r in rows if r['mape_fold_wins']>3],key=lambda r:r['mean_mape'])
    five=[r for r in rows if r['all_five']];guarded=[r for r in rows if r['guarded']]
    selections={'mape':best}
    if five:selections['five']=min(five,key=lambda r:r['mean_mape'])
    if guarded:selections['guarded']=min(guarded,key=lambda r:r['mean_mape'])
    folder=OUT/'joint_tail';folder.mkdir(exist_ok=True)
    for label,row in selections.items():
        target=folder/label;target.mkdir(exist_ok=True);cfg=row['config']
        for o in ALL:
            t=decide(*pars[o],cfg['scale'],cfg['bias']);p=blend(aa[o]['m'],t,cfg['up'],cfg['down']);np.save(target/f'prediction_{o}.npy',p)
    write(folder/'result.json',dict(rows=rows,selections=selections,source=sha(__file__),exposed_history=True))
    print('JOINT_TAIL10',[(k,v['config'],v['mean_mape'],v['comparison']) for k,v in selections.items()],flush=True)

if __name__=='__main__':main()
