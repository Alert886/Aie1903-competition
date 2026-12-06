"""Post-screen complementary directions; exposed-history follow-up, not blind."""
from round11_cell30 import *

SOURCES=['learned/frequency_mean_0.001_1.0','shape/risk_toto_0.1','shape/gaussian_1_0.5','shape/median_3_0.5']

def main():
    aa={o:load(o) for o in ALL};ds={o:np.stack([np.load(OUT/k/f'prediction_{o}.npy')-aa[o]['b'] for k in SOURCES],-1) for o in ALL};rows=[]
    # Modest fixed combinations of opposing metric effects; no official tuning.
    choices=[(.5,0,.5,.5),(.5,.1,.5,.5),(.5,.25,.5,.5),(1,.25,.5,.5),(1,.5,.5,.5),(.5,.25,0,0),(1,.5,0,0)]
    for weights in choices:
        for shrink in [.5,1.]:
            beta=np.array(weights)*shrink;ps={o:a['b']+ds[o]@beta for o,a in aa.items()}
            rows.append(save('combined/fixed_'+'_'.join(map(str,weights))+f'_{shrink}',ps,sources=SOURCES,weights=beta.tolist(),selection_note='Directions selected after earlier exposed-history screen.'))
    # Same directions can instead be learned with causal group constraints.
    d=Data()
    for objective in ['mean','minimax']:
        ps={};records=[]
        for o,a in aa.items():
            ys=[];bs=[];zs=[];tt=[];gg=[]
            for s in ORIGINS:
                if s>=o:continue
                n=min(289,o-s);ys.append(d.values[s:s+n]);bs.append(aa[s]['b'][:n]);zs.append(ds[s][:n]);tt.extend(range(s,s+n));gg.extend([s]*n)
            if not tt:ps[o]=a['b'];records.append(dict(origin=o,fit=False));continue
            beta,info=fit(np.concatenate(ys),np.concatenate(bs),np.concatenate(zs),np.array(tt),np.array(gg),objective,.0001,budget=1)
            delta=ds[o]@beta;support=max(min(289,o-s) for s in ORIGINS if s<o);delta[support:]=0;ps[o]=a['b']+delta
            records.append(dict(origin=o,last_label=max(tt),support=support,**info))
        rows.append(save('combined/causal_'+objective,ps,sources=SOURCES,records=records))
    write(OUT/'combined/result.json',dict(rows=rows,post_screen_followup=True))

if __name__=='__main__':main()
