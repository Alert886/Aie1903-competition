"""Append only known-membership inputs to the exact earlier PFN context."""
import sys,importlib.util,hashlib
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROAD=HERE.parent
sys.path.insert(0,str(ROAD/'batch01'))
from common import read,write

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    spec=importlib.util.spec_from_file_location('fixed_membership',ROAD/'batch16/run.py');grid=importlib.util.module_from_spec(spec);spec.loader.exec_module(grid)
    source=grid.ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert sha(source)=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    ids,first,receipt=grid.mapping(frame);write(HERE/'input_receipt.json',receipt)
    for o in (861,1150):
        dest=HERE/'inputs'/f'{o}.npz'
        if dest.exists():raise FileExistsError(dest)
        oldpath=ROAD/'batch11/inputs'/f'{o}.npz';oldmeta=read(oldpath.with_suffix('.json'))
        assert sha(oldpath)==oldmeta['packet_sha256']
        with np.load(oldpath,allow_pickle=False) as f:old={k:f[k].copy() for k in f.files}
        xx=[]
        for s,rows in grid.visible.visible_rows(o).items():xx.append(grid.features(s,frame,ids,first,'membership')[rows].reshape(-1,37))
        x=np.concatenate(xx)[old['context_indices']];future=grid.features(o,frame,ids,first,'membership')
        np.testing.assert_array_equal(x[:,:32],old['context32']);np.testing.assert_array_equal(future[...,:32],old['future32'])
        assert old['context_label_rows'].max()<o and x.shape==(2040,37)
        arrays={k:old[k] for k in ('context_target','context_label_rows','context_source_origins','context_cells','reference','context_indices')}
        arrays.update(context37=x,future37=future)
        dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,**arrays)
        write(dest.with_suffix('.json'),{'origin':o,'context_rows':2040,'feature_dimensions':[37],
            'min_label':int(old['context_label_rows'].min()),'max_label':int(old['context_label_rows'].max()),
            'current_or_future_truth_present':False,'sunday_labels':False,'legacy_parent_inheritance':True,'seed':1903,
            'target_scale':1e6,'packet_sha256':sha(dest),'plan_sha256':sha(HERE/'PREDECLARED.json'),
            'control_packet_sha256':sha(oldpath),'first32_and_targets_equal_control':True})
    original=(ROAD/'batch11/run_remote.py').read_text(encoding='utf-8')
    substitutions={'for dimension in (32,44):':'for dimension in (37,):',"'four_fits':True":"'two_membership_fits':True",'ALL_FOUR_FITS_COMPLETE':'TWO_MEMBERSHIP_FITS_COMPLETE'}
    source=original
    for old,new in substitutions.items():assert source.count(old)==1;source=source.replace(old,new)
    (HERE/'run_remote.py').write_text(source,encoding='utf-8')
    write(HERE/'REMOTE_RECIPE.json',{'original_sha256':sha(ROAD/'batch11/run_remote.py'),'new_sha256':sha(HERE/'run_remote.py'),'only_substitutions':substitutions})
    print('Two PFN37 packets prepared; exact control context, target, first32 and query identities checked. No1439.',flush=True)

if __name__=='__main__':main()
