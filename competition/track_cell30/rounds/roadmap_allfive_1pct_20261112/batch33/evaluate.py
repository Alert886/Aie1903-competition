import sys,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write
spec=importlib.util.spec_from_file_location('joint33_decode',HERE.parent/'batch23/evaluate.py');decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if (HERE/'selection.json').exists():raise FileExistsError(HERE/'selection.json')
    assert read(HERE/'TERMINAL.json')['status']=='complete';banks={'joint30':{},'joint217':{}};packed={}
    for o in (861,1150):
        p=prior.t.load_base(o)
        for n in (30,217):
            path=HERE/'trained'/f'{o}_{n}.npz';meta=read(path.with_suffix('.json'));assert meta['output_sha256']==sha(path) and meta['input_sha256']==sha(HERE/'inputs'/f'{o}.npz')
            assert meta['frozen_weights'] and not meta['future_target_truth_used'] and meta['actual_forward_calls'][0]['group_counts']==[n+2]
            with np.load(path,allow_pickle=False) as f:
                raw=f['raw_quantiles'][...,:30];levels=f['levels'];support=np.sort(np.maximum(raw,0),axis=0)
                mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1])[:,None,None];mean=(mass*support).sum(0)
                action=decoder.decode(raw,mean,levels).astype(float)
            d=np.clip(action-p[...,None],-.15*p[...,None],.15*p[...,None]);banks[f'joint{n}'][o]=d;packed[f'{o}_joint{n}']=d
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    fits={arm:prior.fit(frame,b) for arm,b in banks.items()};inc=fits['joint217']['min_fit_gain_pct']-fits['joint30']['min_fit_gain_pct']
    eligible=bool(fits['joint217']['success'] and fits['joint217']['min_fit_gain_pct']>=.1 and inc>=.01)
    np.savez_compressed(HERE/'fit_heads.npz',**packed)
    write(HERE/'selection.json',{'arms':fits,'joint217_increment_pp':inc,'eligible_before1439':eligible,
        'chosen_before1439':'joint217' if eligible else None,'joint30_not_fallback':True,'selection_frozen':True,
        'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print({a:v['min_fit_gain_pct'] for a,v in fits.items()},'increment',inc,'eligible',eligible,flush=True)
if __name__=='__main__':main()
