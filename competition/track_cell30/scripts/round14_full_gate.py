"""Follow-up: learn dense correction transfer against past full-fusion errors."""
from round14_dense import *

PARENTS=['shared_p0.01','load_p0.01']

def inputs():
    aa={o:load(o) for o in OLD+[1728]}
    zz={o:np.stack([np.clip(np.load(OUT/'runs'/p/f'prediction_{o}.npy')-a['b'],
                       -.05*a['full'],.05*a['full']) for p in PARENTS],-1) for o,a in aa.items()}
    return aa,zz

def pack_for(d,aa,zz,o):
    parts=[]
    for s in OLD:
        if s>=o:continue
        n=min(289,o-s);times=np.arange(s,s+n);take=times>=o-1152
        if take.any():parts.append((d.values[s:s+n][take],aa[s]['full'][:n][take],zz[s][:n][take],times[take],np.full(take.sum(),s)))
    if not parts:return None
    return dict(zip(['y','b','z','times','groups'],[np.concatenate(x) for x in zip(*parts)]))

def run_full():
    d=Data();aa,zz=inputs();rows=[]
    for penalty in [.001,.01,.1]:
        ps={};records=[]
        for o,a in aa.items():
            pack=pack_for(d,aa,zz,o)
            if pack is None:ps[o]=a['full'];records.append(dict(origin=o,fit=False));continue
            beta,info=fit(pack,penalty);delta=zz[o]@beta
            support=max(min(289,o-s) for s in OLD if s<o);delta[support:]=0
            ps[o]=a['full']+delta;records.append(dict(origin=o,support=support,**info))
        checked=compare_predictions(ps,OLD,True);ss=checked['scores'];rr=checked['reference_scores']
        leave=[compare([s for j,s in enumerate(ss) if j!=i],[s for j,s in enumerate(rr) if j!=i]) for i in range(len(OLD))]
        stable=all(c['gain_percent']>0 and c['metric_wins']>=4 for c in leave)
        name=f'full_gate_p{penalty}';folder=OUT/'full_gate'/name;folder.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():
            assert np.isfinite(p).all() and (p>=0).all();np.save(folder/f'prediction_{o}.npy',p)
        row=dict(name=name,penalty=penalty,parents=PARENTS,records=records,**checked,stable=stable,leave_one_origin_out=leave)
        write(folder/'result.json',row);rows.append(row);print('FULL_GATE14',name,row['comparison'],stable,flush=True)
    write(OUT/'full_gate.json',dict(rows=rows,adaptive_followup=True))

if __name__=='__main__':run_full()
