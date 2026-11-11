"""Matched context/distribution controls for offline PFNv2 predictions."""
import json,time
from pathlib import Path
import numpy as np
import lightgbm as lgb
HERE=Path(__file__).resolve().parent
LEVELS=np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99])

def main():
    out=HERE/'trained_tree';out.mkdir(exist_ok=True)
    for o in (861,1150):
        with np.load(HERE/'inputs'/f'{o}.npz',allow_pickle=False) as bank:arrays={k:bank[k].copy() for k in bank.files}
        for dim in (32,44):
            path=out/f'{o}_{dim}.npz'
            if path.exists():raise FileExistsError(path)
            started=time.perf_counter();x=arrays[f'context{dim}'];query=arrays[f'future{dim}'].reshape(-1,dim);y=arrays['context_target'];parts=[];mean=None
            for level in (None,*LEVELS):
                config={'objective':'regression'} if level is None else {'objective':'quantile','alpha':float(level)}
                model=lgb.train({**config,'learning_rate':.04,'num_leaves':7,'max_depth':3,'min_data_in_leaf':256,'lambda_l2':20.,
                    'seed':1903,'deterministic':True,'force_col_wise':True,'num_threads':4,'verbosity':-1},lgb.Dataset(x,label=y),num_boost_round=60)
                pred=model.predict(query,num_threads=4)
                name='mean' if level is None else 'q'+str(level)
                folder=out/'models'/str(o)/str(dim);folder.mkdir(parents=True,exist_ok=True);(folder/(name+'.txt')).write_text(model.model_to_string(),encoding='utf-8')
                if level is None:mean=pred
                else:parts.append(pred)
            q=np.sort(np.stack(parts),axis=0)
            assert q.shape==(21,8670) and mean.shape==(8670,)
            np.savez_compressed(path,mean=mean,median=q[10],quantiles=q,levels=LEVELS)
            path.with_suffix('.json').write_text(json.dumps({'origin':o,'dimensions':dim,'context_rows':len(x),'models':22,
                'seconds':time.perf_counter()-started,'future_truth_scored':False,'quantile_crossing_repair':'sort'},indent=2),encoding='utf-8')
            print('Matched tree distribution completed',o,dim,round(time.perf_counter()-started,2),flush=True)

if __name__=='__main__':main()
