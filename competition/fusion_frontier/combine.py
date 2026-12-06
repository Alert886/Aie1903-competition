"""Development-only convex stacking; preserve all trials, select once."""
import itertools
from common import *
from screen import candidates

def main():
    data=Data();single=read_json(ROOT/'runs/screening.json');pool={name:(fam,p) for fam,name,p in candidates()}
    chosen=[]
    for family in ['tree','neural','lstm','lstm_sqrt','direct_tree','ttm']:
        names=[]
        for r in single:
            if (r['family']==family or family=='tree' and r['family']=='tree_refine') and r['name'] not in names:
                names.append(r['name'])
                if len(names)==2:break
        chosen.extend(names)
    rows=[]
    for left,right in itertools.combinations(chosen,2):
        if pool[left][0]==pool[right][0]:continue
        for wa,wb in itertools.product([.1,.2,.3,.4,.5],[.05,.1,.2,.3]):
            # Each source is first bounded in log ratio; arithmetic stacking then keeps weights interpretable.
            p={o:(1-wa-wb)*enhanced(o)+wa*blend(enhanced(o),pool[left][1][o],'bounded_log',1.)+
                wb*blend(enhanced(o),pool[right][1][o],'bounded_log',1.) for o in DEV}
            r=evaluate(data,p,DEV);r['target_1pct']=bool(r['target_1pct']);r.update(members=[left,right],weights=[wa,wb]);rows.append(r)
    rows.sort(key=rank);write_json(ROOT/'runs/combination_screen.json',rows)
    print('COMBINATIONS',len(rows),[(r['members'],r['weights'],round(100*(1-r['mean_ratio']),4),r['strict_pass']) for r in rows[:5]])
if __name__=='__main__':main()
