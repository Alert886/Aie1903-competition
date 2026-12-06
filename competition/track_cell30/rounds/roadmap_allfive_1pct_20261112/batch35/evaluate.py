import sys,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write
spec=importlib.util.spec_from_file_location('prior35_decode',HERE.parent/'batch23/evaluate.py');decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if (HERE/'selection.json').exists():raise FileExistsError(HERE/'selection.json')
    assert read(HERE/'TERMINAL.json')['status']=='complete';banks={'unknown_future':{},'future_prior':{}};packed={}
    for o in (861,1150):
        p=prior.t.load_base(o)
        for arm in banks:
            path=HERE/'trained'/f'{o}_{arm}.npz';meta=read(path.with_suffix('.json'))
            assert sha(path)==meta['output_sha256'] and sha(HERE/'inputs'/f'{o}.npz')==meta['input_sha256'] and not meta['new_model_training']
            assert meta['future_target_rows_all_missing'] and meta['actual_finite_future_covariate_rows']==(32 if arm=='future_prior' else 2)
            with np.load(path,allow_pickle=False) as f:
                raw=f['raw_quantiles'];levels=f['levels'];support=np.sort(np.maximum(raw,0),axis=0)
                mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1])[:,None,None];actions=decoder.decode(raw,(mass*support).sum(0),levels).astype(float)
            banks[arm][o]=np.clip(actions-p[...,None],-.15*p[...,None],.15*p[...,None]);packed[f'{o}_{arm}']=banks[arm][o]
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    fits={arm:prior.fit(frame,b) for arm,b in banks.items()};inc=fits['future_prior']['min_fit_gain_pct']-fits['unknown_future']['min_fit_gain_pct']
    eligible=bool(all(v['success'] for v in fits.values()) and fits['future_prior']['min_fit_gain_pct']>=.1 and inc>=.01)
    np.savez_compressed(HERE/'fit_heads.npz',**packed)
    write(HERE/'selection.json',{'arms':fits,'future_prior_increment_pp':inc,'eligible_before1439':eligible,
        'chosen_before1439':'future_prior' if eligible else None,'control_not_fallback':True,'selection_frozen':True,
        'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print({a:v['min_fit_gain_pct'] for a,v in fits.items()},'increment',inc,'eligible',eligible,flush=True)
if __name__=='__main__':main()
