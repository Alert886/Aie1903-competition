"""Small fixed expert-applicability grid on exposed development folds."""
from round17_specialists import *
import itertools

def main(soft=False):
    aa={o:load(o) for o in ALL};experts={o:{t:np.load(OUT/'champions'/t/f'prediction_{o}.npy') for t in TASKS[:5]} for o in ALL}
    rows=[];saved={}
    grid=itertools.product([0,.1,.3],[.1,.3,.6],[.003,.01,.03,.1],[0,.001,.003,.01]) if soft else itertools.product([.1,.3,.6],[.03,.1,.3],[0,.03],[0,.03])
    for r,m,a,z in grid:
        ps={}
        for o in ALL:
            b=aa[o]['b'];q=aa[o]['q'][0];p=experts[o]
            wr=r*b/(b+1e5);wm=m/(1+(b/1e4)**2)
            wa=a*b/(b+1e4) if soft else a*np.maximum(q-1e4,0)/(q+1e4)
            wz=z*b/(b+1e5) if soft else z*np.maximum(q-1e5,0)/(q+1e5)
            weights=wr+wm+wa+wz;assert weights.min()>=0 and weights.max()<=1
            ps[o]=(1-weights)*b+wr*p['rmse']+wm*p['mape']+wa*p['masked1e4']+wz*p['masked1e5']
        name=('soft_' if soft else '')+f'r{r}_m{m}_a{a}_z{z}';score=assess(ps)
        folder=OUT/'fixed_controller'/name;folder.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
        row=dict(name=name,config=dict(rmse=r,mape=m,masked1e4=a,masked1e5=z,soft=soft),
                 selection='Fixed policies selected on six exposed development folds; NOT independent validation',**score)
        write(folder/'result.json',row);rows.append(row)
    write(OUT/('fixed_controller_soft.json' if soft else 'fixed_controller.json'),dict(rows=rows,source=sha(__file__)))
    ranked=sorted(rows,key=lambda r:(r['comparison']['metric_wins'],r['comparison']['fold_wins'],r['comparison']['gain_percent']),reverse=True)
    for r in ranked[:3]:print('FIXED_CONTROLLER17',r['name'],r['comparison'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--soft',action='store_true');a=p.parse_args();main(a.soft)
