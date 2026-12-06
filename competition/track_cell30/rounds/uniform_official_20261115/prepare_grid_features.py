"""Use raw Grid distribution forecasts as covariates, not selected Grid ensembles."""
from pathlib import Path
import importlib.util,json
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent;ROOT=P.parents[2]

def main():
    gp=ROOT/'track_grid273/rounds/all5_1pct_and_rank1_20261114'
    spec=importlib.util.spec_from_file_location('raw_grid_mix',gp/'build_native.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    native=np.load(gp/'native_mixture.npz');parent=np.load(P/'inputs/parent_native.npz')
    cdf=pd.read_csv(P/'inputs/weekday.csv');gdf=pd.read_csv(ROOT/'round66_grid273_sunday_protocol_20261104/weekday_train.csv')
    assert cdf.iloc[:,0].equals(gdf.iloc[:,0]);cy=cdf.iloc[:,1:].to_numpy(float);gy=gdf.iloc[:,1:].to_numpy(float)
    membership=pd.read_csv(ROOT/'track_grid273/rounds/weighted_r70_20261109/inputs/input/data/grid_cell_membership.csv')
    groups=[[list(gdf.columns[1:]).index(v) for v in membership.loc[membership.cell_id==name,'grid_id']] for name in cdf.columns[1:]]
    assert all(groups) and sorted(sum(groups,[]))==list(range(273))
    hist=np.column_stack([gy[:,ids].sum(1) for ids in groups]);result={};metadata={}
    for o in [336,625,861,1150,1439,1728]:
        q=mod.mixture(o) if o==336 else {k:native[f'{k}_{o}'] for k in ['q25','q50','q75','mean']}
        n=o-290;b=parent[f'latest_{o}'];ratio=np.median(cy[:n]/np.maximum(hist[:n],1),0)
        columns=[]
        for kind in ['q25','q50','q75','mean']:
            # Sum of per-grid marginal quantiles is only a feature, NOT a calibrated aggregate quantile.
            future=np.column_stack([q[kind][:,ids].sum(1) for ids in groups])*ratio[None]
            columns.append(np.clip(np.log(np.maximum(future,1)/np.maximum(b,1)),-4,4))
        result[f'x_{o}']=np.stack(columns,-1).astype(np.float32)
        metadata[str(o)]={'ratio_fit_min_original':290,'ratio_fit_max_original':o-1,'ratio_range':[float(ratio.min()),float(ratio.max())]}
    np.savez_compressed(P/'inputs/grid_forecast_features.npz',**result)
    (P/'grid_feature_provenance.json').write_text(json.dumps({'method':'raw native forecast sums, mapped by past-only median ratios; no physical additivity claim','origins':metadata,'source':'same frozen nine native Grid families as build_native.py, excludes learned Grid mixing and cross-track G2'},indent=2));print('Grid forecast features ready')

if __name__=='__main__':main()
