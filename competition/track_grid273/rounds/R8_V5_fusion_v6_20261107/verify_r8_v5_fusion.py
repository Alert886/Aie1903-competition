"""Reconstruct the frozen R8/V5 blend without running the selection optimizer."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

NAMES = ('MAE','RMSE','MAPE','MAPE_ge_10000','MAPE_ge_100000')
SCALES = np.array([127380.5978,556363.2156,580.2534,49.1858,41.3050])
OFFICIAL = np.array([128799.8793,562749.5159,219.0422,49.5387,41.2184])

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def errors(y,p):
    e = np.abs(y-p)
    return np.r_[e.mean(),np.linalg.norm(e.ravel())/np.sqrt(e.size),
                 [100*np.mean(e[m]/y[m]) for m in (y>0,y>=10000,y>=100000)]]

def reconstruct(base,members,names,weights):
    geo = np.exp(np.log(np.maximum(members,1e-12)).mean(axis=0))
    safe = np.maximum(geo,1.)
    proposals = dict(geo_raw=geo,geo_floor1=safe,
        arithmetic_floor1=np.maximum(members.mean(axis=0),1.),
        median_floor1=np.maximum(np.median(members,axis=0),1.))
    for cutoff in (1000,10000,100000,500000,1000000):
        gate = np.maximum(0.,np.minimum(1.,(cutoff-base)/(.3*cutoff)))
        proposals['low_'+str(cutoff)] = base+gate*(safe-base)
    consensus = 1/(1+(members.std(axis=0)/(members.mean(axis=0)+1))**2)
    proposals['consensus'] = base+consensus*(safe-base)
    for cutoff in (100,1000,10000):
        gate = np.maximum(0.,np.minimum(1.,(cutoff-safe)/(.7*cutoff)))*consensus
        proposals['tiny_vote_'+str(cutoff)] = base+gate*np.minimum(safe-base,0.)
    assert list(proposals)==names
    log = np.log10(base)
    t = [np.clip((log-lo)/width,0,1) for lo,width in ((2.5,1.),(3.7,.6),(5.,.7))]
    bands = np.array([1-t[0],t[0]-t[1],t[1]-t[2],t[2]])
    assert bands.min()>=0
    np.testing.assert_allclose(bands.sum(axis=0),1.,atol=1e-15)
    w = np.array(weights).reshape(4,len(names))
    assert w.min()>=-1e-14 and w.sum(axis=1).max()<=1+1e-8
    # Independent weighted summation instead of the optimizer's design matrix.
    delta = sum(.8*bands[k]*sum(w[k,j]*(proposals[name]-base)
                 for j,name in enumerate(names)) for k in range(4))
    forecast = np.maximum(base+delta,0.)
    assert np.isfinite(forecast).all()
    return forecast

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    a = parser.parse_args();root=a.root
    out=root/'r8_v5_fusion_v6_20261107';aligned=root/'r8_aligned_20261107'
    reference=root/'v5_reference_windows_20261107'
    frozen=json.loads((out/'selection.json').read_text());selected=frozen['selected']
    plan=json.loads((out/'plan.json').read_text());audit=json.loads((aligned/'audit.json').read_text())
    assert digest(aligned/'audit.json')==plan['r8_audit_sha256']
    assert digest(root/'input/fuse_r8_v5.py')==plan['source_sha256']
    manifest=json.loads((reference/'manifest.json').read_text())
    truth=pd.read_csv(root/'input/data/grid_train.csv').iloc[:,1:].to_numpy(float)
    template=pd.read_csv(root/'input/data/grid_test.csv')
    assert digest(root/'input/data/grid_train.csv')==json.loads((aligned/'plan.json').read_text())['canonical_sha256']
    forecasts={};bases={};rows={};count=0
    for origin in (861,1150,1439,1728):
        bp=reference/f'prediction_{origin}.npy';mp=aligned/f'members_{origin}.npy'
        assert digest(bp)==manifest['predictions'][str(origin)]['prediction_sha256']
        assert digest(mp)==audit['origins'][str(origin)]['members_sha256']
        for proof in audit['origins'][str(origin)]['seeds']:
            original=Path(proof['checkpoint_path'])
            # Delta archives retain the original relative experiment paths.
            relative=original.relative_to('/ai/aie1903/work/grid273_r70_gpu_20261106')
            path=root/relative
            if path.exists():
                assert digest(path)==proof['checkpoint_sha256'];count+=1
            else:
                assert origin in (1439,1728),path
            assert proof['prediction_bitwise_equal'] and proof['future_mutation_equal']
            assert proof['max_training_label']==origin-1
        bases[origin]=np.load(bp,allow_pickle=False)
        forecasts[origin]=reconstruct(bases[origin],np.load(mp,allow_pickle=False),frozen['options'],selected['weights'])
        if origin>=1439:
            np.testing.assert_allclose(forecasts[origin],np.load(out/f'{selected["profile"]}_prediction_{origin}.npy'),rtol=2e-14,atol=1e-8)
        if origin<1728:
            y=truth[origin:origin+289];v,b=errors(y,forecasts[origin]),errors(y,bases[origin])
            recorded=selected['retrospective'] if origin==1439 else selected['per_window'][(861,1150).index(origin)]
            np.testing.assert_allclose(v,[recorded['metrics'][n] for n in NAMES],rtol=2e-14,atol=1e-8)
            rows[str(origin)]=dict(metrics=dict(zip(NAMES,v)),relative_changes_pct=dict(zip(NAMES,100*(v/b-1))),
                fixed_r70_gain_pct=float(100*(1-np.mean(v/SCALES)/np.mean(b/SCALES))))
    csv=out/'grid273_R8_V5_FUSION_V6.csv';parsed=pd.read_csv(csv)
    assert parsed.shape==(289,274) and parsed.columns.equals(template.columns)
    assert parsed.timestamp.equals(template.timestamp)
    values=parsed.iloc[:,1:].to_numpy(float)
    assert np.isfinite(values).all() and (values>=0).all()
    np.testing.assert_allclose(values,forecasts[1728],rtol=2e-14,atol=1e-8)
    assert digest(csv)==json.loads((out/'export.json').read_text())['candidate_sha256']
    d=values-bases[1728];norms=np.array([np.abs(d).mean(),np.linalg.norm(d.ravel())/np.sqrt(d.size)])
    assert (norms<=selected['formal_fraction_budget']*OFFICIAL[:2]+1e-6).all()
    result=dict(candidate_sha256=digest(csv),selected_profile=selected['profile'],
       independent_reconstruction=True,checked_checkpoint_hashes=count,
       prior_gpu_replay_and_future_mutation_audit_sha256=digest(aligned/'audit.json'),
       historical=rows,formal_change_norms=norms.tolist(),
       conditional_official_mae_rmse_upper=(OFFICIAL[:2]+norms+1e-8).tolist(),
       bounds_conditions=plan['bound_conditions'],official_result=None,
       formal_r8_weights_retrained=False,new_gpu_prefix_training_runs=6,
       verification_source_sha256=digest(Path(__file__)))
    (out/'independent_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
