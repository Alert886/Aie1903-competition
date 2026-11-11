"""FIT qualification only; numerical failure never triggers late generation."""
import sys,importlib.util,hashlib
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROAD=HERE.parent
sys.path.insert(0,str(ROAD/'batch06'))
import signed_teacher as prior
from common import read,write

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    dest=HERE/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert read(HERE/'TERMINAL.json')['status']=='complete'
    spec=importlib.util.spec_from_file_location('pfn_physical',ROAD/'batch11/evaluate_fit.py');decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
    frame=pd.read_csv(prior.t.ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    bank={};packed={}
    for o in (861,1150):
        path=HERE/f'trained_pfn/{o}_37.npz';meta=read(path.with_suffix('.json'))
        assert meta['origin']==o and meta['dimensions']==37 and not meta['future_truth_scored']
        assert sha(path)==meta['output_sha256'] and sha(HERE/f'inputs/{o}.npz')==meta['input_sha256']
        with np.load(path,allow_pickle=False) as native:bank[o],_=decoder.physical(native,prior.t.load_base(o))
        packed[str(o)]=bank[o]
    fit=prior.fit(frame,bank);control=read(ROAD/'batch11/selection.json')['arms']['pfn32'];increment=fit['min_fit_gain_pct']-control['min_fit_gain_pct']
    eligible=bool(fit['success'] and fit['min_fit_gain_pct']>=.1 and increment>=.01)
    write(dest,{'new_pfn37':fit,'frozen_pfn32_control':control,'minimum_FIT_increment_pp':increment,'eligible_before1439':eligible,
        'selection_frozen':True,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(HERE/'fit_heads.npz',**packed)
    print({'minFIT_gain_pct':fit['min_fit_gain_pct'],'increment_pp':increment,'eligible_before1439':eligible},flush=True)

if __name__=='__main__':main()
