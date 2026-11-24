import json,sys,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
METHODS=['pointwise_equal','temporal_equal','cell_temporal_equal','cell_temporal_minimax']
STRENGTHS=[.25,.5,1.]
def score(y,p):
    e=np.abs(y-p)
    return np.array([e.mean(),np.sqrt(np.mean(e*e)),100*np.mean(e[y>0]/y[y>0]),100*np.mean(e[y>=1e4]/y[y>=1e4]),100*np.mean(e[y>=1e5]/y[y>=1e5])])
def write(name,obj):
    (ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--confirm',action='store_true');ap.add_argument('--stage2',action='store_true');ap.add_argument('--raw',action='store_true');args=ap.parse_args()
    bank=np.load(ROOT/'feature_bank.npz');y=bank['y']
    methods=METHODS if not args.stage2 else ['pointwise_balanced','cell_temporal_balanced','cell_temporal_rmse','cell_temporal_lowflow','cell_temporal_midflow','cell_temporal_highflow','cell_temporal_safemax']
    selection_file='GPU_STAGE2_SELECTION.json' if args.stage2 else 'GPU_SELECTION.json'
    strengths=STRENGTHS
    if args.raw:
        methods=['raw_five','raw_balanced','raw_loghuber','raw_mean'];strengths=[.05,.1,.25];selection_file='RAW_CURVE_SELECTION.json'
    def proposal(z):
        if args.raw:return np.clip(z['raw']-z['parent'],-.10*np.maximum(z['parent'],1000.),.10*np.maximum(z['parent'],1000.))
        return z['delta']
    if not args.confirm:
        assert not (ROOT/selection_file).exists(),'Development selection already frozen'
        results=[]
        for method in methods:
            for strength in strengths:
                windows={}
                for o in [861,1150]:
                    z=np.load(ROOT/f'pred_{o}_{method}.npz');p=z['parent'];candidate=np.maximum(0,p+strength*proposal(z));yy=y[o-290:o-290+289]
                    s=score(yy,candidate);ref=score(yy,p);gain=100*(1-s/ref)
                    windows[str(o)]={'metrics':s.tolist(),'gain_parent_pct':gain.tolist(),'mean_gain_pct':float(gain.mean())}
                means=[r['mean_gain_pct'] for r in windows.values()]
                worst=min(min(r['gain_parent_pct']) for r in windows.values())
                eligible=min(means)>=.15 and worst>=-.25
                results.append({'method':method,'strength':strength,'windows':windows,'eligible':bool(eligible),'worst_day_mean_gain_pct':min(means),'worst_metric_gain_pct':worst})
        eligible=[r for r in results if r['eligible']]
        selected=max(eligible,key=lambda r:r['worst_day_mean_gain_pct']) if eligible else None
        write(selection_file,{'selected':selected,'all_configurations':results,'confirmation_1439_read':False,'official_score':'unknown'})
        print(json.dumps({'selected':selected,'development_results':[{k:r[k] for k in ['method','strength','worst_day_mean_gain_pct','worst_metric_gain_pct','eligible']} for r in results]},indent=2))
    else:
        sel=json.loads((ROOT/selection_file).read_text())['selected']
        if sel is None: raise RuntimeError('No development-qualified candidate; cannot confirm/export')
        method,strength=sel['method'],sel['strength'];ys=[];ps=[];rs=[];windows={}
        for o in [861,1150,1439]:
            z=np.load(ROOT/f'pred_{o}_{method}.npz');ref=z['parent'];p=np.maximum(0,ref+strength*proposal(z));yy=y[o-290:o-290+289]
            gains=100*(1-score(yy,p)/score(yy,ref));windows[str(o)]={'metrics':score(yy,p).tolist(),'gain_parent_pct':gains.tolist()};ys.append(yy);ps.append(p);rs.append(ref)
        pooled=score(np.concatenate(ys),np.concatenate(ps));gain=100*(1-pooled/score(np.concatenate(ys),np.concatenate(rs)))
        eligible=gain.mean()>=.25 and gain.min()>=0 and min(min(w['gain_parent_pct']) for w in windows.values())>=-.25
        result={'eligible':bool(eligible),'method':method,'strength':strength,'windows':windows,'pooled_metrics':pooled.tolist(),'pooled_gain_parent_pct':gain.tolist(),'pooled_mean_gain_pct':float(gain.mean()),'official_score':'unknown','historical_dates_independent':False}
        write('RAW_CURVE_CONFIRMATION.json' if args.raw else ('GPU_STAGE2_CONFIRMATION.json' if args.stage2 else 'GPU_CONFIRMATION.json'),result);print(json.dumps(result,indent=2))
if __name__=='__main__': main()
