"""DEV-only diagnostics for causal smoothing without temporal downsampling."""
from pathlib import Path
import argparse,hashlib,json,sys,time
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent;P=R.parent
DEV=[720,864,1008];WIDTHS=[3,6,12];MAX_WIDTH=12
G=P/'temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none'
TRAIN=P/'lstm_scratch/data/cell_217_train.csv'

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,value):
    assert not p.exists();p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def smooth(a,k):
    assert a.ndim==2 and len(a)>=k and k>=1
    return np.lib.stride_tricks.sliding_window_view(a,k,axis=0).mean(-1)
def prepare(values,origin,width):
    past=np.ascontiguousarray(values[:origin],dtype=np.float64)
    n=(origin-MAX_WIDTH+1)//32*32
    assert n>=32 and width in [1]+WIDTHS
    filtered=smooth(past,width)
    x=np.ascontiguousarray(filtered[-n:].T,dtype=np.float32)
    assert x.shape==(217,n)
    # All widths terminate at the same original timestamps and have the same patch count.
    return x,dict(first_output_timestamp_index=origin-n,last_output_timestamp_index=origin-1,
        earliest_input_index=origin-n-width+1,input_points=n,patches=n//32,width=width)
def anchor_smooth(past,forecast,width):
    assert len(forecast)==289
    joined=np.concatenate([past[-(width-1):],forecast],axis=0) if width>1 else forecast.copy()
    out=smooth(joined,width)
    assert out.shape==forecast.shape
    return out
def delta(past,g,q,width):
    m=anchor_smooth(past,g,width)
    ratio=np.ones_like(m);np.divide(q,m,out=ratio,where=m>0)
    return g*(np.clip(ratio,.5,1.5)-1)

def register():
    files=[Path(__file__),TRAIN,*[G/f'{o}.npy' for o in DEV],
           P/'foundation_temporal_20261018/protocol.json',P/'foundation_temporal_20261018/diagnostics_development.json',
           P/'accuracy_shape_next/shape.py',P/'temporal_round_20261018/joint_frozen.json']
    write(R/'diagnostic_protocol.json',dict(created_unix=time.time(),DEV=DEV,widths=WIDTHS,seed=42,
        current=G.relative_to(P).as_posix(),source_sha256={p.relative_to(P).as_posix():sha(p) for p in files},
        quantities='Visible prefix roughness and input patch counts; DEV residual cellmean-energy fraction,lag1/6/12 centered autocorrelation,causal movingmean centeredenergy ratio and single seed42 within-cell shuffled diagnostic control.',
        safety='DEV futuretruth used only to describe residuals, never to form model inputs or candidate directions. No future-assisted prediction or fit saved. NoCONF input/cache/score read, noGPU, no new weights.',
        hypothesis='Past aggregation cut visible context from22-31patches to1-10. Keep5minute timestamps while smoothing to separate high-frequency attenuation from loss of context tokens. Higher residual autocorrelation does not establish predictability or an achievable gain.',
        planned_CPU_checks='Same timestamp and contextlength acrosswidth1/3/6/12,explicit sliding loop,prefix1e12mutation,truncatedprefix,delta identity whenq=smoothedg,zero/constantnonnegative guards,firststep uses onlypasttail,last289uses forecasts up to289.',
        literature=[dict(url='https://arxiv.org/html/2605.20119v2',finding='Toto2patchsize32 and parallelforecast output; this data preprocessing does not modify its architecture.'),
            dict(url='https://github.com/cure-lab/LTSF-Linear',finding='Original decomposition-based forecasting implementation motivates distinguishing smooth level and residual; no reproduction of DLinear.'),
            dict(url='https://github.com/kwuking/TimeMixer',finding='Original multi-scale decomposition implementation; our proposedfixedpreprocessor is not TimeMixer or learned multiscale mixing.')]))
    print('DIAGNOSTICS_REGISTERED',sha(R/'diagnostic_protocol.json'))

def run():
    reg=read(R/'diagnostic_protocol.json')
    for path,digest in reg['source_sha256'].items():assert sha(P/path)==digest,path
    values=pd.read_csv(TRAIN).iloc[:,1:].to_numpy(dtype=np.float64)
    rows=[];checks=[];rng=np.random.default_rng(42)
    for origin in DEV:
        g=np.load(G/f'{origin}.npy',allow_pickle=False)
        y=values[origin:origin+289];error=g-y
        centered=error-error.mean(0,keepdims=True)
        shuffled=np.empty_like(centered)
        for cell in range(217):shuffled[:,cell]=centered[rng.permutation(289),cell]
        mean_energy=float(289*np.sum(error.mean(0)**2)/np.sum(error**2))
        correlations={}
        for lag in [1,6,12]:
            left=centered[:-lag];right=centered[lag:]
            correlations[str(lag)]=float(np.sum(left*right)/np.sqrt(np.sum(left**2)*np.sum(right**2)))
        for width in [1]+WIDTHS:
            x,info=prepare(values,origin,width)
            changed=values.copy();changed[origin:]=1e12
            np.testing.assert_array_equal(x,prepare(changed,origin,width)[0])
            np.testing.assert_array_equal(x,prepare(values[:origin],origin,width)[0])
            expected=np.stack([values[j-width+1:j+1].mean(0) for j in range(origin-info['input_points'],origin)])
            np.testing.assert_array_equal(x,expected.T.astype(np.float32))
            m=anchor_smooth(values[:origin],g,width)
            np.testing.assert_array_equal(delta(values[:origin],g,m,width),np.zeros_like(g))
            for q in [np.zeros_like(g),10*m]:
                d=delta(values[:origin],g,q,width)
                assert (abs(d)<=.5*g+1e-8).all() and (g*.995+d>=0).all()
            np.testing.assert_allclose(m[0],np.concatenate([values[origin-width+1:origin],g[:1]]).mean(0),rtol=0,atol=1e-8)
            np.testing.assert_allclose(m[288],g[289-width:289].mean(0),rtol=0,atol=1e-8)
            checks.append(dict(origin=origin,**info,prefix_mutation_max_error=0.,same_length_control=True,last_step_finite=True))
            if width==1:continue
            smooth_error=smooth(centered,width);shuffle_error=smooth(shuffled,width)
            ratio=float(np.mean(smooth_error**2)/np.mean(centered**2))
            shuffle_ratio=float(np.mean(shuffle_error**2)/np.mean(centered**2))
            past=values[:origin];past_s=smooth(past,width)
            roughness=float(np.mean(np.diff(past_s,axis=0)**2)/np.mean(np.diff(past,axis=0)**2))
            old_meta=read(P/'foundation_temporal_20261018/runs/forecasts'/f'raw_k{width}'/f'{origin}.json')
            rows.append(dict(origin=origin,width=width,cellmean_residual_energy_fraction=mean_energy,
                centered_residual_autocorrelation=correlations,
                centered_movingmean_energy_ratio=ratio,within_cell_shuffled_energy_ratio=shuffle_ratio,
                visible_prefix_increment_energy_ratio=roughness,
                old_aggregated_context_points=old_meta['coarse_context'],old_aggregated_patch_count=old_meta['coarse_context']//32,
                matched_clock_context_points=info['input_points'],matched_clock_patch_count=info['patches']))
    summary={str(w):dict(movingmean_energy_ratio=float(np.mean([r['centered_movingmean_energy_ratio'] for r in rows if r['width']==w])),
        shuffled_energy_ratio=float(np.mean([r['within_cell_shuffled_energy_ratio'] for r in rows if r['width']==w])),
        historical_roughness_ratio=float(np.mean([r['visible_prefix_increment_energy_ratio'] for r in rows if r['width']==w]))) for w in WIDTHS}
    write(R/'diagnostics_development.json',dict(protocol_sha256=sha(R/'diagnostic_protocol.json'),rows=rows,summary=summary,
        CPU_checks=checks,CPU_cases=len(checks),future_truth_only_for_descriptive_DEV_residuals=True,
        no_forecast_fitted_or_scored=True,no_CONF=True,no_GPU=True,not_achievable_gain_claim=True))
    print(json.dumps(summary,indent=2));print('CPU_CHECKS',len(checks))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','run']);args=p.parse_args();globals()[args.mode]()
