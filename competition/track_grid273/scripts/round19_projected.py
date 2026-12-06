"""Bounded zero-sum projection: avoid shrinking every position for one outlier."""
from round19_core import *

def project(b,r,cap,axis):
    # Weighted box projection: sum b*clip(r-lambda,-cap,cap)=0.
    lo=r.min(axis,keepdims=True)-cap;hi=r.max(axis,keepdims=True)+cap
    for _ in range(48):
        mid=(lo+hi)*.5;s=(b*np.clip(r-mid,-cap,cap)).sum(axis,keepdims=True)
        lo=np.where(s>0,mid,lo);hi=np.where(s>0,hi,mid)
    return b*np.clip(r-(lo+hi)*.5,-cap,cap)

def delta(b,p,mode,cap,parent):
    r=np.log1p(p)-np.log1p(b)
    if mode=='time':return project(b,r,cap,0)
    if mode=='network':return project(b,r,cap,1)
    out=np.zeros_like(b)
    if mode=='parent':
        for g in np.unique(parent):
            ids=parent==g;out[:,ids]=project(b[:,ids],r[:,ids],cap,1)
    else:
        step=int(mode.removeprefix('block'))
        for start in range(0,len(b),step):
            sl=slice(start,start+step);out[sl]=project(b[sl],r[sl],cap,0)
    return out

def run():
    d=Data();aa={o:load(o) for o in ALL};mapping=pd.read_csv(ROOT/'data/grid273/grid_cell_membership.csv').set_index('grid_id')
    parent=np.array([int(mapping.loc[g,'cell_id'].split('_')[1])-1 for g in d.columns]);rows=[]
    # Start from the immutable Round16 level; compare independently with both references.
    for mode in ['time','block72','block144','network','parent']:
        for cap in [.025,.1]:
            dd={task:{o:delta(a['b16'],a[task],mode,cap,parent) for o,a in aa.items()} for task in ['mape','masked1e4']}
            for task in ['mape','masked1e4','equal']:
                ps={o:np.maximum(a['b16']+(dd['mape'][o]+dd['masked1e4'][o])*.5 if task=='equal' else a['b16']+dd[task][o],1) for o,a in aa.items()}
                name=f'project_{mode}_c{cap}_{task}'
                rows.append(save(name,ps,aa,mode=mode,cap=cap,task=task,source=sha(__file__)))
    write(OUT/'projection_screen.json',dict(rows=rows,complete=True))

if __name__=='__main__':run()
