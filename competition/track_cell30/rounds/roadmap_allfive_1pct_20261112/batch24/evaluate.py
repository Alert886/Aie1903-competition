"""Compare the pooled recipe to both frozen target-only controls."""
import sys,hashlib,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch06'))
import signed_teacher as prior
from common import *
import pandas as pd

OUT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    dest=OUT/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert read(OUT/'TERMINAL.json')['status']=='complete'
    spec=importlib.util.spec_from_file_location('latent_points_decode',OUT.parent/'batch23/evaluate.py');decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    bank={};metadata={};saved={};fingerprints={}
    for o in (861,1150):
        path=OUT/'trained'/f'{o}.npz';meta=read(path.with_suffix('.json'));metadata[str(o)]=meta
        assert sha(path)==meta['output_sha256'] and sha(OUT/'inputs'/f'{o}.npz')==meta['input_sha256'] and meta['backbone_frozen']
        assert meta['training_max_label_original']<meta['validation_first_label_original'] and meta['validation_last_label_original']==o-1
        with np.load(path,allow_pickle=False) as data:arrays={k:data[k].copy() for k in data.files}
        with np.load(OUT.parent/'batch23/trained'/f'{o}.npz',allow_pickle=False) as old:
            fingerprints[str(o)]={'control_mean':float(np.max(abs(arrays['control_mean']-old['control_mean']))),
                'control_quantiles':float(np.max(abs(arrays['control_quantiles']-old['control_quantiles'])))}
        assert max(fingerprints[str(o)].values())==0
        p=prior.t.load_base(o);actions=decoder.decode(arrays['fitted_quantiles'],arrays['fitted_mean'],arrays['levels'])
        bank[o]=np.clip(actions-p[...,None],-.15*p[...,None],.15*p[...,None]);saved[str(o)]=bank[o]
    fit=prior.fit(frame,bank);controls=read(OUT.parent/'batch23/selection.json')['arms'];best=max(v['min_fit_gain_pct'] for v in controls.values())
    increment=fit['min_fit_gain_pct']-best;eligible=bool(fit['success'] and fit['min_fit_gain_pct']>=.1 and increment>=.01)
    write(dest,{'pooled':fit,'frozen_controls':controls,'increment_over_best_control_pp':increment,'eligible_before1439':eligible,
        'selection_frozen':True,'control_fingerprints':fingerprints,'prefix_training':metadata,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'fit_heads.npz',**saved)
    print({'minimum_FIT_gain_pct':fit['min_fit_gain_pct'],'increment_over_best_control_pp':increment,'eligible_before1439':eligible},flush=True)

if __name__=='__main__':main()
