"""Causal constrained refit using new Toto-tail directions against Round09."""
from round09_constrained import solve,correction_basis
from round10_toto_tail import *
import torch

def main(mult,minimax):
    torch.set_num_threads(4);d=Data();arrays={o:load(o) for o in ALL};special=read(OUT/'evaluation.json')['selected_specialist']['name']
    for o,a in arrays.items():
        a['b']=np.load(ROOT.parent/'round09_20261102/selected'/f'prediction_{o}.npy')
        expert=np.load(OUT/f'risk_decoder/mult{mult}'/f'expert_{o}.npy');a['delta']=np.clip(expert-a['b'],-.1*a['b'],.1*a['b'])
        a['m']=np.load(OUT/f'candidates/{special}'/f'prediction_{o}.npy')
    zz={o:correction_basis(a) for o,a in arrays.items()};ps={};records=[]
    name=f'tail{mult}_minimax{minimax}';folder=OUT/'refit_gate'/name;folder.mkdir(parents=True,exist_ok=True)
    for o in ALL:
        prior=[s for s in ORIGINS if s<o]
        if not prior:ps[o]=arrays[o]['b'];records.append(dict(origin=o,fit=False));continue
        ys=[];bs=[];zs=[];times=[];groups=[]
        for s in prior:
            n=min(289,o-s);ys.append(d.values[s:s+n]);bs.append(arrays[s]['b'][:n]);zs.append(zz[s][:n]);times.extend(range(s,s+n));groups.extend([s]*n)
        beta,info=solve(np.concatenate(ys),np.concatenate(bs),np.concatenate(zs),np.array(times),np.array(groups),True,minimax)
        p=arrays[o]['b']+(zz[o]*beta).sum(-1);maximum_lead=max(min(289,o-s) for s in prior);p[maximum_lead:]=arrays[o]['b'][maximum_lead:]
        assert np.isfinite(p).all() and (p>=-1e-8).all();ps[o]=p.clip(0)
        records.append(dict(origin=o,last_fit_label=max(times),**info))
    refs=[evaluate(d,o,arrays[o]['b']) for o in ORIGINS];rows=[]
    for shrink in [1.,.5,.25]:
        sub=folder/f'shrink{shrink}';sub.mkdir(exist_ok=True);scores=[]
        for o in ALL:
            p=arrays[o]['b']+shrink*(ps[o]-arrays[o]['b']);np.save(sub/f'prediction_{o}.npy',p)
            if o<1728:scores.append(evaluate(d,o,p))
        c=compare(scores,refs);rows.append(dict(shrink=shrink,comparison=c,qualifies=qualifies(c,6),all_five=c['metric_wins']==5 and qualifies(c,6),scores=scores))
    write(folder/'result.json',dict(rows=rows,records=records,multiplier=mult,minimax=minimax,specialist=special,source=sha(__file__),exposed_history=True))
    print('REFIT_GATE10',name,[(r['shrink'],r['comparison']) for r in rows],flush=True)

if __name__=='__main__':
    for mult in [.25,1,4]:
        for minimax in [True,False]:main(mult,minimax)
