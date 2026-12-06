"""Small fixed grid for complementary gates, using exposed development folds only."""
from round18_centered import *
from itertools import combinations

OUT=ROOT.parent/'round18_complement_20261103'
SOURCES={
 'distribution':'round18_centered_20261103/runs/distribution_c0.25_minimax',
 'four_risks':'round18_centered_20261103/runs/distribution_c0.1_allow_mape',
 'time_mape':'round18_shape_20261103/runs/time_mape_a0.1',
 'time_masked':'round18_shape_20261103/runs/time_masked1e4_a0.1',
 'network_mape':'round18_shape_20261103/runs/network_mape_a0.1',
 'rank_equal':'round18_shape_20261103/runs/rank_equal_a0.1',
}

def run():
    aa={name:{o:np.load(ROOT.parent/folder/f'prediction_{o}.npy') for o in ALL} for name,folder in SOURCES.items()}
    rows=[]
    for left,right in combinations(SOURCES,2):
        for weight in [.25,.5,.75]:
            ps={o:weight*aa[left][o]+(1-weight)*aa[right][o] for o in ALL}
            name=f'{left}_{weight}_{right}';folder=OUT/'runs'/name;folder.mkdir(parents=True,exist_ok=True)
            row=dict(name=name,left=SOURCES[left],right=SOURCES[right],left_weight=weight,source=sha(__file__),**assess(ps))
            write(folder/'result.json',row)
            for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
            rows.append(row)
            if row['comparison']['metric_wins']>=4:print('COMPLEMENT18',name,row['comparison'],flush=True)
    write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==45))

if __name__=='__main__':run()
