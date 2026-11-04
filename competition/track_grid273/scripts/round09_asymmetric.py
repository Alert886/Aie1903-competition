"""Low-dimensional sign/scale Toto gate; no fit on the current fold labels."""
from round09_gate import *
import itertools

def predict(a,c):
    b=a['b'];delta=a['delta'];q=a['q']
    down=1/(1+(b/c['threshold'])**2)
    if c['shape']=='uncertainty':down*=1/(1+(q[6]-q[2])/(b+1e4))
    p=b+c['up']*np.maximum(delta,0)+c['down']*down*np.minimum(delta,0)
    w=c.get('mape_weight',0)/(1+(b/c.get('mape_threshold',1000))**4)
    return (1-w)*p+w*a['m']

def main():
    aa={o:load(o) for o in ALL};d=Data();refs=[evaluate(d,o,aa[o]['b']) for o in ORIGINS];rows=[]
    configs=[dict(up=u,down=v,threshold=t,shape=s) for u,v,t,s in itertools.product([0,.5,1,2],[.5,1,2],[1e4,1e5,1e6],['level','uncertainty'])]
    def check(cfg):
        scores=[evaluate(d,o,predict(aa[o],cfg)) for o in ORIGINS];c=compare(scores,refs)
        return dict(config=cfg,comparison=c,qualifies=qualifies(c,6),all_five=c['metric_wins']==5 and c['fold_wins']>3 and c['worst_regression']<=2,
            mean_metrics={k:float(np.mean([s[k] for s in scores])) for k in KEYS})
    for c in configs:rows.append(check(c))
    key=lambda r:(r['all_five'],r['qualifies'],r['comparison']['gain_percent'])
    parent=max(rows,key=key)
    # Separate second stage, explicitly selection on exposed history.
    for weight,threshold in itertools.product([.01,.03,.1,.3],[100,300,1000]):
        cfg=dict(parent['config'],mape_weight=weight,mape_threshold=threshold);rows.append(check(cfg))
    ranked=sorted(rows,key=key,reverse=True);best=ranked[0];folder=OUT/'asymmetric_selected';folder.mkdir(exist_ok=True)
    for o,a in aa.items():np.save(folder/f'prediction_{o}.npy',predict(a,best['config']))
    write(OUT/'asymmetric.json',dict(rows=rows,best=best,parent=parent,exposed_history=True,source=sha(__file__)))
    print('ASYMMETRIC09',json.dumps(best),flush=True)

if __name__=='__main__':main()
