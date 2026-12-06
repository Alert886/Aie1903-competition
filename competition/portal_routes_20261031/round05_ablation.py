"""Factorial check: point decision versus confidence shrinkage, fixed weight."""
from round05_protocol import *

def main():
    register();d=Data();directory=OUT/'hybrid_ablation'
    write(directory/'registration.json',dict(source=sha(__file__),weight=.2,
        decisions=['native_q45','risk'],confidence=[False,True],coefficient_search=False,
        purpose='Separate the two mechanisms changed by the foundation recipe',exposed_history=True))
    rows=[]
    for family in ['chronos','timesfm']:
        for transform in ['raw','log1p']:
            name=f'{family}_{transform}'
            for decision in ['native_q45','risk']:
                for confidence in [False,True]:
                    predictions={}
                    for o in ORIGINS:
                        q=np.load(OUT/'hybrid'/name/f'quantiles_{o}.npy');b=baseline(o)
                        p=np.load(OUT/'hybrid'/name/f'point_{o}.npy') if decision=='risk' else .5*(q[3]+q[4])
                        weight=1/(1+(q[6]-q[2])/np.maximum(b,THRESHOLDS[0])) if confidence else 1.
                        predictions[o]=b+.2*weight*np.clip(p-b,-.25*b,.25*b)
                    rows.append(dict(expert=name,decision=decision,confidence=confidence,**result(predictions)))
    write(directory/'result.json',dict(rows=rows,exposed_history=True))
    for r in rows:print('ABLATION05',TRACK,r['expert'],r['decision'],r['confidence'],r['comparison']['gain_percent'],r['comparison']['metric_wins'],flush=True)

if __name__=='__main__':main()
