"""Separate bounded-tradeoff probe; preserves all failed strict selections."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def score(y,p):
    e=np.abs(y-p)
    return np.array([e.mean(),np.sqrt((e*e).mean()),100*np.mean(e[y>0]/y[y>0]),100*np.mean(e[y>=1e4]/y[y>=1e4]),100*np.mean(e[y>=1e5]/y[y>=1e5])])
def write(n,j): (ROOT/n).write_text(json.dumps(j,indent=2,allow_nan=False),encoding='utf-8')
def one(o,method,strength,y):
    z=np.load(ROOT/f'pred_{o}_{method}.npz');b=z['parent'];p=np.maximum(0,b+strength*z['delta']);yy=y[o-290:o-290+289]
    s,base=score(yy,p),score(yy,b);g=100*(1-s/base)
    return {'metrics':s.tolist(),'parent_metrics':base.tolist(),'gain_parent_pct':g.tolist(),'mean_gain_pct':float(g.mean()),'worst_metric_gain_pct':float(g.min())},p,b,yy
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--confirm',action='store_true');args=ap.parse_args();plan=json.loads((ROOT/'AVERAGE_RISK_PLAN.json').read_text());y=np.load(ROOT/'feature_bank.npz')['y']
    if not args.confirm:
        assert not (ROOT/'AVERAGE_RISK_SELECTION.json').exists(),'Selection already frozen'
        results=[]
        for method in plan['methods_to_compare']:
            for strength in plan['strengths']:
                w={str(o):one(o,method,strength,y)[0] for o in plan['development_origins']}
                worst_mean=min(x['mean_gain_pct'] for x in w.values());worst=min(x['worst_metric_gain_pct'] for x in w.values())
                results.append({'method':method,'strength':strength,'windows':w,'worst_day_mean_gain_pct':worst_mean,'worst_metric_gain_pct':worst,'eligible':bool(worst_mean>=.5 and worst>=-1.5)})
        eligible=[r for r in results if r['eligible']]
        selected=max(eligible,key=lambda r:r['worst_day_mean_gain_pct']) if eligible else None
        write('AVERAGE_RISK_SELECTION.json',{'selected':selected,'all_configurations':results,'confirmation_window_not_yet_evaluated':True,'purpose':'Bounded-cost mean relative error probe, not an all-five improvement.'})
        print(json.dumps({'selected':selected,'summary':[{k:r[k] for k in ['method','strength','worst_day_mean_gain_pct','worst_metric_gain_pct','eligible']} for r in results]},indent=2))
    else:
        selected=json.loads((ROOT/'AVERAGE_RISK_SELECTION.json').read_text())['selected'];assert selected is not None
        ws={};ps=[];bs=[];ys=[]
        for o in [861,1150,1439]:
            w,p,b,yy=one(o,selected['method'],selected['strength'],y);ws[str(o)]=w;ps.append(p);bs.append(b);ys.append(yy)
        pooled=score(np.concatenate(ys),np.concatenate(ps));base=score(np.concatenate(ys),np.concatenate(bs));g=100*(1-pooled/base)
        eligible=bool(g.mean()>=.5 and g.min()>=-1.5 and min(w['mean_gain_pct'] for w in ws.values())>=.5 and min(w['worst_metric_gain_pct'] for w in ws.values())>=-1.5)
        write('AVERAGE_RISK_CONFIRMATION.json',{'eligible_average_probe':eligible,'strict_all_five_improvement':bool(g.min()>=0),'method':selected['method'],'strength':selected['strength'],'windows':ws,'pooled_metrics':pooled.tolist(),'pooled_parent_metrics':base.tolist(),'pooled_gain_parent_pct':g.tolist(),'pooled_mean_gain_pct':float(g.mean()),'official_score':'unknown','historical_dates_previously_explored':True,'selection_sha256':hashlib.sha256((ROOT/'AVERAGE_RISK_SELECTION.json').read_bytes()).hexdigest()})
        print((ROOT/'AVERAGE_RISK_CONFIRMATION.json').read_text())
if __name__=='__main__':main()
