"""One scalar MAPE calibration from previously observed forecasts only."""
import argparse
from common import *
from round08_mape import OUT,ORIGINS,weighted_median

SOURCE=OUT/'evaluation/42,1903,2026_mape_direct_250_750_1500'

def scale_at(data,predictions,origin,strength):
    ys=[];ps=[];tt=[]
    for o in ORIGINS:
        if o>=origin:continue
        n=min(289,origin-o);ys.append(data.values[o:o+n]);ps.append(predictions[o][:n]);tt.extend(range(o,o+n))
    if not tt:return 1.,dict(last_label=None,raw_scale=1.)
    y=np.concatenate(ys);p=np.concatenate(ps);times=np.array(tt);_,idx,count=np.unique(times,return_inverse=True,return_counts=True)
    mask=(y>0)&(p>0);ratios=(y/np.maximum(p,1e-12))[mask]
    w=(p/np.maximum(y,1e-12)/count[idx,None])[mask]
    alpha=float(weighted_median(ratios[:,None],w[:,None])[0]);alpha=float(np.clip(alpha,0,2))
    assert times.max()<origin
    return (1-strength)+strength*alpha,dict(last_label=int(times.max()),raw_scale=alpha)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--aggregate',choices=['arithmetic','geometric','median'],default='arithmetic');args=parser.parse_args()
    if args.aggregate!='arithmetic':SOURCE=SOURCE.with_name(SOURCE.name+'_'+args.aggregate)
    d=Data();parent=read(SOURCE/'summary.json')['best'];base={o:np.load(SOURCE/f'best_{o}.npy') for o in ORIGINS}
    rows=[]
    for strength in [0.,.5,1.]:
        folder=OUT/'calibration'/args.aggregate/str(strength);folder.mkdir(parents=True,exist_ok=True);scores=[];history=[]
        for o in ORIGINS:
            alpha,info=scale_at(d,base,o,strength);pred=base[o]*alpha;np.save(folder/f'prediction_{o}.npy',pred)
            scores.append(dict(origin=o,**evaluate(d,o,pred)));history.append(dict(origin=o,scale=alpha,**info))
        row=dict(strength=strength,mean_mape=float(np.mean([s['MAPE'] for s in scores])),max_mape=float(max(s['MAPE'] for s in scores)),scores=scores,history=history,parent=parent)
        rows.append(row);print('MAPE_SCALE',strength,row['mean_mape'],row['max_mape'],history,flush=True)
    write(OUT/'calibration'/args.aggregate/'summary.json',dict(rows=rows,best=min(rows,key=lambda r:(r['mean_mape'],r['max_mape'])),exposed_history=True,official_score=None))
