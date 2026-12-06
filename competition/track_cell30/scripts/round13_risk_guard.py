"""Post-ablation follow-up: cap conflicting high-flow distribution corrections."""
from round13_cell30 import *

def risk_mask(a,kind):
    b=a['b'];high=1-1/(1+(b/1e6)**2)
    if kind=='high':return high
    if kind=='high_down':return high*(a['risk']<0)
    if kind=='high_up':return high*(a['risk']>0)
    if kind=='disagree':return high*(np.sign(a['risk'])!=np.sign(a['fast']+a['slow']))
    raise ValueError(kind)

def main():
    aa={o:load(o) for o in ALL};rows=[]
    for kind in ['high','high_down','high_up','disagree']:
        for fraction in [.25,.5,1.]:
            ps={o:a['b']-fraction*risk_mask(a,kind)*a['risk'] for o,a in aa.items()}
            rows.append(save(f'risk_guard/{kind}_{fraction}',ps,kind=kind,fraction=fraction))
    write(OUT/'risk_guard/result.json',dict(rows=rows,post_ablation_followup=True))

if __name__=='__main__':main()
