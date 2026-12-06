"""Pack one fixed, visible-only context for two matched feature sets."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch09'))
import prepare as state
from common import *
import pandas as pd
OUT=Path(__file__).resolve().parent

def main():
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    for o in (861,1150):
        dest=OUT/'inputs'/f'{o}.npz'
        if dest.exists():raise FileExistsError(dest)
        groups=state.visible.visible_rows(o);xx=[];y=[];p=[];row=[];source=[];cell=[]
        for s,rows in groups.items():
            xx.append(state.state_features(s,frame)[rows].reshape(-1,44));y.append(state.t.truth(s,frame)[rows].ravel());p.append(state.t.load_base(s)[rows].ravel())
            row.extend(np.repeat(s+np.array(rows),30));source.extend(np.repeat(s,len(rows)*30));cell.extend(np.tile(np.arange(30),len(rows)))
        x=np.concatenate(xx);yy=np.concatenate(y);pp=np.concatenate(p);row=np.array(row);source=np.array(source);cell=np.array(cell)
        rng=np.random.default_rng(1903);idx=np.concatenate([np.sort(rng.choice(np.flatnonzero(cell==j),68,replace=False)) for j in range(30)])
        assert len(idx)==2040 and len(np.unique(idx))==2040 and row[idx].max()<o and (source[idx]<o).all()
        future=state.state_features(o,frame);reference=state.t.load_base(o)
        arrays={'context32':x[idx,:32],'context44':x[idx],'context_target':(yy[idx]-pp[idx])/1e6,
                'context_label_rows':row[idx],'context_source_origins':source[idx],'context_cells':cell[idx],
                'future32':future[...,:32],'future44':future,'reference':reference,'context_indices':idx}
        dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**arrays)
        metadata={'origin':o,'context_rows':2040,'feature_dimensions':[32,44],'min_label':int(row[idx].min()),'max_label':int(row[idx].max()),
            'current_or_future_truth_present':False,'sunday_labels':False,'legacy_parent_inheritance':True,
            'seed':1903,'target_scale':1e6,'packet_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),
            'plan_sha256':hashlib.sha256((OUT/'PREDECLARED.json').read_bytes()).hexdigest()}
        write(dest.with_suffix('.json'),metadata);print('Packed offlinePFN context',metadata,flush=True)

if __name__=='__main__':main()
