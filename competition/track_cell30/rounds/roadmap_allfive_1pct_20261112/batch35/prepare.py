import sys,hashlib,shutil
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch07'))
import visible_training as visible
import signed_teacher as prior
from common import read,write
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    for o in (861,1150):
        dest=HERE/'inputs'/f'{o}.npz'
        if dest.exists():raise FileExistsError(dest)
        source=HERE.parent/'batch33/inputs'/f'{o}.npz';meta=read(source.with_suffix('.json'));assert sha(source)==meta['input_sha256']
        with np.load(source,allow_pickle=False) as f:history=f['history'][:,:30].copy();times=f['timestamps'].copy();future=f['future_timestamps'].copy()
        n=o-290;ref=np.full((n,30),np.nan);origins=np.full(n,-1,int);leads=np.full(n,-1,int);refs={}
        for s,rows in visible.visible_rows(o).items():
            assert s<o and s+max(rows)<o;index=s+np.array(rows)-290;ref[index]=prior.t.load_base(s)[rows];origins[index]=s;leads[index]=rows
            refs[str(s)]=sha(prior.t.CACHE/f'origins/{s}/expected_prediction.npy')
        assert np.isnan(ref[:46]).all() and np.isfinite(ref[46:]).all()
        np.testing.assert_array_equal(np.flatnonzero(origins>=0)+290,np.arange(336,o));assert (origins[46:]<o).all()
        dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,history=history,historical_source_reference=ref,
            reference_source_origins=origins,reference_source_leads=leads,reference_future=prior.t.load_base(o),timestamps=times,future_timestamps=future)
        write(dest.with_suffix('.json'),{'origin':o,'max_observation_original':o-1,'input_sha256':sha(dest),'plan_sha256':sha(HERE/'PREDECLARED.json'),
            'current_or_future_truth_present':False,'no_new_sunday_access':True,'legacy_forecast_inheritance':True,
            'historical_reference_unavailable_weekday_rows':46,'source_reference_sha256':refs,
            'current_future_prior_sha256':sha(prior.t.CACHE/f'origins/{o}/expected_prediction.npy'),'only_prediction_field_used_for_future_reference':True})
    shutil.copyfile(HERE.parent/'batch33/source_reference.json',HERE/'source_reference.json')
    print('Pastcachedforecast streams + knownfutureprior packed; initial46reference rows remainNaN, nofuturetruth.')
if __name__=='__main__':main()
