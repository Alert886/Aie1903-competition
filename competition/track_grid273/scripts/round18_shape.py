"""Level-preserving expert transfer; causal learned gates and fixed policy controls."""
from round18_centered import *

OUT=ROOT.parent/'round18_shape_20261103'

def transfer(b,p,mode):
    if mode=='rank':
        # Ties inherit baseline ordering: a constant floor supplies no timing information.
        order=np.lexsort((b,p),axis=0)
        ranks=np.argsort(order,axis=0)
        return np.take_along_axis(np.sort(b,axis=0),ranks,axis=0)-b
    delta=b*np.clip(np.log1p(p)-np.log1p(b),-.25,.25)
    if mode=='time':return delta-b*delta.sum(0,keepdims=True)/b.sum(0,keepdims=True)
    if mode=='network':return delta-b*delta.sum(1,keepdims=True)/b.sum(1,keepdims=True)
    raise ValueError(mode)

def shape_basis(a,pp,mode):
    b=a['b'];parts=[]
    for task in ['rmse','mape','masked1e4','masked1e5']:
        z=transfer(b,pp[task],mode)
        # Scale whole columns (or rows) without breaking the preserved marginal.
        axis=1 if mode=='network' else 0
        scale=np.maximum(1,np.max(abs(z)/np.maximum(b,1),axis=axis,keepdims=True)/.25)
        parts.append(z/scale)
    return np.stack(parts,-1)

def save(name,ps,**meta):
    folder=OUT/'runs'/name;folder.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
    row=dict(name=name,source=sha(__file__),**meta,**assess(ps));write(folder/'result.json',row)
    print('SHAPE18',name,row['comparison'],flush=True)
    return row

def run():
    d=Data();aa,pp=inputs();rows=[]
    for mode in ['rank','time','network']:
        zz={o:shape_basis(aa[o],pp[o],mode) for o in ALL}
        for task,j in [('rmse',0),('mape',1),('masked1e4',2),('masked1e5',3),('equal',None)]:
            for strength in [.1,.4]:
                ps={o:np.maximum(aa[o]['b']+strength*(zz[o].mean(-1) if j is None else zz[o][...,j]),1) for o in ALL}
                rows.append(save(f'{mode}_{task}_a{strength}',ps,mode=mode,task=task,strength=strength,kind='fixed'))
        for objective in ['mean','minimax','allow_mape','allow_rmse']:
            ps={};records=[]
            for o in ALL:
                active=support(o)
                if not active.any():ps[o]=aa[o]['b'].copy();records.append(dict(origin=o,fit=False));continue
                beta,info=fit(mature(d,aa,zz,o),objective)
                delta=zz[o]@beta;delta[~active]=0;ps[o]=np.maximum(aa[o]['b']+delta,1)
                records.append(dict(origin=o,**info))
            rows.append(save(f'{mode}_learned_{objective}',ps,mode=mode,objective=objective,records=records,kind='learned'))
        write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==42))

if __name__=='__main__':run()
