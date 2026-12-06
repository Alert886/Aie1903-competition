"""Prepare the frozen conditional direction matrix, only at FIT origins."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch05'))
import train_risk as t
from common import *
import pandas as pd
OUT=Path(__file__).resolve().parent

def gated(p,heads):
    low=1-1/(1+np.exp(-np.log(p/3e5)/.35));high=1/(1+np.exp(-np.log(p/1e6)/.35))
    g=np.stack([low,1-low-high,high],axis=-1)
    assert g.min()>=-1e-14
    np.testing.assert_allclose(g.sum(-1),1.,atol=1e-14)
    return (heads[...,None]*g[...,None,:]).reshape(289,30,15)

def main():
    path=OUT/'fit_inputs.npz'
    if path.exists():raise FileExistsError(path)
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    packed={}
    with np.load(OUT.parent/'batch07/fit_heads.npz',allow_pickle=False) as bank:
        for o in t.FIT:
            p=t.load_base(o);packed.update({f'{o}_p':p,f'{o}_y':t.truth(o,frame),f'{o}_d':gated(p,bank[str(o)])})
    np.savez_compressed(path,**packed)
    print('Prepared2 FIT windows,15 fixed gated directions; no1439 arrays.')

if __name__=='__main__':main()
