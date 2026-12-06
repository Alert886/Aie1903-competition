import sys,importlib.util,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROAD=HERE.parent;ROOT=ROAD.parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def main():
    if (HERE/'cisco/inputs/1728.npz').exists():raise FileExistsError('Native packet already prepared')
    cross=ROOT/'track_cell30/rounds/regularized_maximin_20261112/diagnostic/crossseries'
    sys.path.insert(0,str(cross));import prepare as canonical
    # Archived helper moved into diagnostic/crossseries; rebind its input paths to the same SHA-verified files.
    canonical.CELL=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    canonical.AUX=ROOT/'track_cell30/rounds/weekend_transfer_20261111/inputs/cell_217_train.csv'
    history,dates,names,difference=canonical.load_prefix(1438)
    assert history.shape==(1438,217)
    template=ROOT/'track_cell30/rounds/second_guarded_residual_20261111/references/frozen/cell_30_test.csv'
    target=pd.read_csv(template);assert target.shape==(289,31) and target.iloc[:,1:].isna().all().all()
    future=pd.to_datetime(target.iloc[:,0]).to_numpy(dtype='datetime64[ns]').astype('int64')
    np.testing.assert_array_equal(future,pd.date_range(dates[-1]+pd.Timedelta(minutes=5),periods=289,freq='5min').asi8)
    for folder in ('cisco','error','pfn'):
        (HERE/folder/'inputs').mkdir(parents=True,exist_ok=True)
        (HERE/folder/'PREDECLARED.json').write_bytes((HERE/'PREDECLARED.json').read_bytes())
    out=HERE/'cisco/inputs/1728.npz';np.savez_compressed(out,history=history,timestamps=dates.asi8,future_timestamps=future,columns=np.asarray(names,dtype='U'))
    write(out.with_suffix('.json'),{'origin':1728,'maximum_observation_original':1727,'evaluation_future_truth_present':False,
        'new_sunday_access':False,'input_sha256':sha(out),'plan_sha256':sha(HERE/'cisco/PREDECLARED.json'),'cache_references':{},
        'source_mapping_preflight_sha256':sha(cross/'source_preflight.json'),'source_template_sha256':sha(template),
        'sunday_observations_parsed':0,'target_aux_mapping_maxdiff':difference})
    worker=(ROAD/'batch25/run_remote.py').read_text(encoding='utf-8');(HERE/'cisco/run_remote.py').write_text(worker,encoding='utf-8')
    records={}
    for name,source in (('cisco',ROAD/'batch25/frozen_core.py'),('error',ROAD/'batch30/frozen_core.py')):
        text=source.read_text(encoding='utf-8');changes={'default=[861,1150]':'default=[1728]',
            'issubset({861,1150,1439})':'issubset({861,1150,1439,1728})'}
        for old,new in changes.items():assert text.count(old)==1;text=text.replace(old,new)
        dest=HERE/name/'frozen_core.py';dest.write_text(text,encoding='utf-8')
        (HERE/name/'source_reference.json').write_bytes((ROAD/'batch25/source_reference.json').read_bytes())
        records[name]={'original':str(source),'original_sha256':sha(source),'new_sha256':sha(dest),'only_main_origin_parser_changes':changes}
    text=(ROAD/'batch30/run_remote.py').read_text(encoding='utf-8');assert "for arm in ('relative',):" in text
    (HERE/'error/run_remote.py').write_text(text,encoding='utf-8')
    pfn=(ROAD/'batch20/postfreeze/run_remote.py').read_text(encoding='utf-8');assert pfn.count('for o in (1439,):')==1
    (HERE/'pfn/run_remote.py').write_text(pfn.replace('for o in (1439,):','for o in (1728,):'),encoding='utf-8')
    write(HERE/'CORE_REUSE.json',records)
    # Strictly past SourceS error history, with old visible_rows semantics unchanged.
    for name in ('common','preflight','prepare'):sys.modules.pop(name,None)
    sys.path.insert(0,str(ROAD/'batch07'));import visible_training as visible
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0,nrows=1438)
    ys=[];ps=[];rows=[];sources=[];leads=[]
    for s,take in visible.visible_rows(1728).items():
        idx=s+np.asarray(take);assert idx.max()<1728
        ys.append(frame.iloc[idx-290].to_numpy(float));ps.append(visible.t.load_base(s)[take]);rows.extend(idx);sources.extend([s]*len(take));leads.extend(take)
    y=np.concatenate(ys);p=np.concatenate(ps);np.testing.assert_array_equal(rows,np.arange(336,1728))
    out=HERE/'error/inputs/1728.npz'
    np.savez_compressed(out,relative_history=np.arcsinh(((y-p)/p)/.15),context_label_rows=np.asarray(rows),
        context_source_origins=np.asarray(sources),context_source_leads=np.asarray(leads),reference=visible.t.load_base(1728))
    write(out.with_suffix('.json'),{'origin':1728,'maximum_observation_original':1727,'future_truth_present':False,
        'no_new_sunday_access':True,'input_sha256':sha(out),'plan_sha256':sha(HERE/'error/PREDECLARED.json')})
    for name in ('cisco','error'):write(HERE/name/'RECIPE_IDENTITY.json',{'worker_source':str(ROAD/('batch25' if name=='cisco' else 'batch30')/'run_remote.py'),
        'worker_bytes_unchanged':True,'worker_sha256':sha(HERE/name/'run_remote.py'),'new_seed_or_hyperparameter_search':False})
    print('Prepared formal weekday1438 Cisco217 and1392past error contexts; noSunday/future observations.')
if __name__=='__main__':main()
