"""Repackage only previously sealed canonical217 prefixes and trusted caches."""
import sys,hashlib,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch01'))
from common import *
import pandas as pd

OUT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    source=ROOT/'track_cell30/rounds/crossseries_forecast_risk_20261111';target=OUT.parent/'batch23'
    for o in (861,1150):
        n=o-290;old=source/'inputs'/f'{n}.npz';meta=read(old.with_suffix('.json'));dest=OUT/'inputs'/f'{o}.npz'
        if dest.exists():raise FileExistsError(dest)
        assert sha(old)==meta['input_sha256'] and meta['max_label_weekday']==n-1 and meta['mapping_fitted_through_weekday']<n-128
        assert meta['sunday_observations_parsed']==0 and not meta['future_truth_present']
        for key,p in [('preflight_sha256',source/'source_preflight.json'),('preparer_sha256',source/'prepare.py'),('plan_sha256',source/'PLAN.json')]:assert sha(p)==meta[key]
        with np.load(old,allow_pickle=False) as f:arrays={k:f[k].copy() for k in ('history','timestamps','future_timestamps','columns')}
        with np.load(target/'inputs'/f'{o}.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(arrays['history'][:,:30],f['history']);np.testing.assert_array_equal(arrays['timestamps'],f['timestamps'])
            np.testing.assert_array_equal(arrays['future_timestamps'],f['future_timestamps'])
            assert arrays['columns'][:30].tolist()==['target/'+str(c) for c in f['columns']]
        dates=pd.to_datetime(arrays['timestamps']);assert not (dates.dayofweek>=5).any()
        assert arrays['history'].shape==(n,217) and np.isfinite(arrays['history']).all() and arrays['history'].min()>=0
        dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,**arrays)
        refs={}
        for suffix,original in [('target_cache',target/'trained'/f'{o}_training_cache.npz'),
                ('target_trace',target/'trained'/f'{o}_rollout_trace.npz'),('target_raw',target/'trained'/f'{o}.npz')]:
            p=dest.parent/f'{o}_{suffix}.npz';shutil.copyfile(original,p);refs[p.name]=sha(p)
        uniques=len({hashlib.sha256(np.ascontiguousarray(arrays['history'][:288,j]).tobytes()).hexdigest() for j in range(217)})
        write(dest.with_suffix('.json'),{'origin':o,'history_rows':n,'maximum_observation_original':o-1,'shape':[n,217],
            'evaluation_future_truth_present':False,'past_labels_present_for_training':True,'new_sunday_access':False,
            'input_sha256':sha(dest),'source217_packet_sha256':sha(old),'source217_meta_sha256':sha(old.with_suffix('.json')),
            'plan_sha256':sha(OUT/'PREDECLARED.json'),'cache_references':refs,'first288_unique_valuecolumns':uniques,
            'entity_count_not_independent_dates':217})
    (OUT/'frozen_core.py').write_bytes((target/'run_remote.py').read_bytes())
    (OUT/'source_reference.json').write_bytes((target/'source_reference.json').read_bytes())
    write(OUT/'CORE_REUSE.json',{'source_core_sha256':sha(target/'run_remote.py'),'copied_core_sha256':sha(OUT/'frozen_core.py'),
        'reused_23_still_rejected':True,'target_inputs_identical':True,'new_raw_CSV_reads':False})
    print('Canonical217 weekday prefixes packed; target caches reused, no rawCSV/Sunday read.')

if __name__=='__main__':main()
