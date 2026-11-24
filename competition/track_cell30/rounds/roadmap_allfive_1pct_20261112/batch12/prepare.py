"""Prepare exactly19 declared directions and three frozen parents onFIT only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch05'))
import train_risk as t
from common import *
import pandas as pd
OUT=Path(__file__).resolve().parent

def main():
    dest=OUT/'fit_inputs.npz'
    if dest.exists():raise FileExistsError(dest)
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    root=OUT.parent;files={k:np.load(root/folder/'fit_heads.npz',allow_pickle=False) for k,folder in [('visible','batch07'),('state','batch09'),('pfn','batch11')]}
    risk=np.load(root/'batch02/predictions.npz',allow_pickle=False);gates=np.load(root/'batch04/predictions.npz',allow_pickle=False);clock=np.load(root/'batch01/wiring_predictions.npz',allow_pickle=False)
    names=[f'{group}_{head}' for group in ('visible','state','pfn32') for head in METRICS]+['E08','E10','E14','weekday_clock_empirical']
    packed={};counts={}
    for o in t.FIT:
        p=t.load_base(o)
        parts=[files['visible'][str(o)],files['state'][str(o)],files['pfn'][f'{o}_pfn32'],
            (risk[f'{o}_E08_mask1m']-risk[f'{o}_control'])[...,None],(risk[f'{o}_E10_mixture']-risk[f'{o}_control'])[...,None],
            (gates[f'{o}_guarded_m1']-p)[...,None],
            (clock[f'{o}_correct']-prediction('round81_cell30_eight_phase_harmonic_bayes_20261104',o,'c30_r81_eight_phase_ultra_mae_rmse'))[...,None]]
        raw=np.concatenate(parts,axis=-1);assert raw.shape==(289,30,19)
        d=np.clip(raw,-.15*p[...,None],.15*p[...,None]);counts[str(o)]={n:int(np.count_nonzero(d[...,i]!=raw[...,i])) for i,n in enumerate(names)}
        r65=prediction('round65_cell30_seven_family_grand_pareto_20261104',o,'causal_selected');r81=prediction('round81_cell30_eight_phase_harmonic_bayes_20261104',o,'c30_r81_eight_phase_ultra_mae_rmse')
        packed.update({f'{o}_y':t.truth(o,frame),f'{o}_d':d,f'{o}_source':p,f'{o}_R65':r65,f'{o}_R81':r81})
    for f in [*files.values(),risk,gates,clock]:f.close()
    np.savez_compressed(dest,**packed);write(OUT/'basis.json',{'names':names,'per_component_clip_counts':counts,'no1439':True})
    print('Prepared19 fixed joint directions,2FIT windows,3parents; no1439.')

if __name__=='__main__':main()
