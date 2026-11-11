import sys,hashlib,shutil
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch07'))
import visible_training as visible
import signed_teacher as prior
from common import ROOT,read,write
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    source=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert sha(source)=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    for o in (861,1150):
        path=HERE/'inputs'/f'{o}.npz'
        if path.exists():raise FileExistsError(path)
        path.parent.mkdir(exist_ok=True);groups=visible.visible_rows(o);truth=[];base=[];labels=[];sources=[];lead=[]
        for s,rows in groups.items():
            assert s+max(rows)<o;truth.append(prior.t.truth(s,frame)[rows]);base.append(prior.t.load_base(s)[rows])
            labels.extend(s+np.array(rows));sources.extend([s]*len(rows));lead.extend(rows)
        y=np.concatenate(truth);p=np.concatenate(base);labels=np.array(labels)
        np.testing.assert_array_equal(labels,np.arange(336,o));assert y.shape==(o-336,30) and (p>0).all()
        np.testing.assert_array_equal(y,frame.iloc[46:o-290].to_numpy(float))
        absolute=(y-p)/1e6;relative=np.arcsinh(((y-p)/p)/.15)
        np.savez_compressed(path,absolute_history=absolute,relative_history=relative,context_label_rows=labels,
            context_source_origins=np.array(sources),context_source_leads=np.array(lead),reference=prior.t.load_base(o))
        write(path.with_suffix('.json'),{'origin':o,'maximum_observation_original':int(labels.max()),'context_first_original':336,
            'input_sha256':sha(path),'plan_sha256':sha(HERE/'PREDECLARED.json'),'future_truth_present':False,
            'no_new_sunday_access':True,'legacy_parent_inheritance':True,'source_weekday_sha256':sha(source)})
    for name in ('frozen_core.py','source_reference.json'):shutil.copyfile(HERE.parent/'batch24'/name,HERE/name)
    print('Two causal OOF error-stream histories packed; only past labels, no1439.')
if __name__=='__main__':main()
