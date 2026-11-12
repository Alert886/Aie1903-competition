"""Build only unchanged formal-origin teachers; no new outer-risk/weight search."""
import sys,hashlib,json,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROAD=HERE.parent
sys.path.insert(0,str(ROAD/'batch01'));import common
ROOT=common.ROOT;read=common.read;write=common.write
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
    if (HERE/'local_heads.npz').exists():raise FileExistsError('CPU teachers already built')
    assert sha(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv')=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0,nrows=1438)
    assert frame.shape==(1438,30) and (pd.to_datetime(frame.index).dayofweek<5).all()
    template=pd.read_csv(ROOT/'track_cell30/rounds/second_guarded_residual_20261111/references/frozen/cell_30_test.csv',index_col=0)
    assert template.shape==(289,30) and template.isna().all().all()
    clock_view=pd.concat([frame,template]);assert clock_view.iloc[1438:].isna().all().all()
    refs={};receipts={}
    for directory,name,csv,manifest in [
        ('round65_cell30_seven_family_grand_pareto_20261104','causal_selected',ROOT/'cell30_R65_SEVEN_FAMILY_GRAND_PARETO_PURE_CAUSAL.csv',ROOT/'round65_cell30_seven_family_grand_pareto_20261104/submissions/manifest.json'),
        ('round81_cell30_eight_phase_harmonic_bayes_20261104','c30_r81_eight_phase_ultra_mae_rmse',ROOT/'track_cell30/submissions/cell30_R81_EIGHT_PHASE_ULTRA_MAE_RMSE.csv',ROOT/'round81_cell30_eight_phase_harmonic_bayes_20261104/evaluation.json')]:
        expected=next(x['sha256'] for x in read(manifest)['exports'] if x['file']==csv.name);assert sha(csv)==expected
        f=pd.read_csv(csv,index_col=0,float_precision='round_trip');assert f.index.equals(template.index) and f.columns.equals(template.columns)
        refs[(directory,name)]=f.to_numpy(float);receipts[name]={'csv':str(csv),'sha256':expected,'export_precision':'10decimal original CSV, not bitwise original .npy'}
    original=common.prediction
    def prediction(directory,o,name):return refs[(directory,name)].copy() if o==1728 else original(directory,o,name)
    common.prediction=prediction
    sys.path.insert(0,str(ROAD/'batch07'));import visible_training as visible
    state=module('formal30_state',ROAD/'batch09/prepare.py');scalar=module('formal30_scalar',ROAD/'batch13/run.py')
    spatial=module('formal30_children',ROAD/'batch22/run.py');grid=module('formal30_grid',ROAD/'batch16/run.py');pava=module('formal30_pava',ROAD/'batch27/run.py')
    for name,m in [('visible',visible),('state',state),('spatial',spatial),('pava',pava)]:
        m.OUT=HERE/'cpu_models'/name;m.OUT.mkdir(parents=True,exist_ok=True)
    (spatial.OUT/'NUMERICAL_REPAIR.json').write_bytes((ROAD/'batch22/NUMERICAL_REPAIR.json').read_bytes())
    a,am=visible.teachers(1728,clock_view);b,bm=state.teachers(1728,clock_view)
    c,cm=scalar.heads(1728,clock_view);ids,first,gm=grid.mapping(frame)
    child,childm=spatial.teachers(1728,clock_view,grid,ids,'own_plus_children')
    monotone,mm=pava.teachers(1728,clock_view)
    np.savez_compressed(HERE/'local_heads.npz',visible=a,state=b,entity=c['direct'],spatial=child,PAVA=monotone,scalar=c['direct'])
    write(HERE/'local_metadata.json',{'visible':am,'state':bm,'scalar':cm,'children':childm,'PAVA':mm,'grid_membership':gm,
        'formal_covariate_bridge':receipts,'future_clock_only_traffic_allNaN':True,'max_new_observation_original':1727})
    # Same 68 examples perCell and sample order as original11/20 PFN32.
    xx=[];ys=[];ps=[];row=[];source=[];cell=[]
    for s,rows in visible.visible_rows(1728).items():
        xx.append(state.state_features(s,clock_view)[rows,...,:32].reshape(-1,32));ys.append(visible.t.truth(s,clock_view)[rows].ravel());ps.append(visible.t.load_base(s)[rows].ravel())
        row.extend(np.repeat(s+np.asarray(rows),30));source.extend(np.repeat(s,len(rows)*30));cell.extend(np.tile(np.arange(30),len(rows)))
    x=np.concatenate(xx);y=np.concatenate(ys);p=np.concatenate(ps);row=np.asarray(row);source=np.asarray(source);cell=np.asarray(cell)
    rng=np.random.default_rng(1903);idx=np.concatenate([np.sort(rng.choice(np.flatnonzero(cell==c),68,replace=False)) for c in range(30)])
    assert len(np.unique(idx))==2040 and row[idx].max()<1728
    path=HERE/'pfn/inputs/1728.npz'
    np.savez_compressed(path,context32=x[idx],context_target=(y[idx]-p[idx])/1e6,context_label_rows=row[idx],context_source_origins=source[idx],
        context_cells=cell[idx],future32=state.state_features(1728,clock_view)[...,:32],reference=visible.t.load_base(1728),context_indices=idx)
    write(path.with_suffix('.json'),{'origin':1728,'context_rows':2040,'feature_dimensions':[32],'min_label':int(row[idx].min()),'max_label':int(row[idx].max()),
        'current_or_future_truth_present':False,'sunday_labels':False,'legacy_parent_inheritance':True,'seed':1903,'target_scale':1e6,
        'packet_sha256':sha(path),'plan_sha256':sha(HERE/'pfn/PREDECLARED.json')})
    print('Built fixed formal1728 CPU teachers and PFN32 context; no blending fit or current truth.')
if __name__=='__main__':main()
