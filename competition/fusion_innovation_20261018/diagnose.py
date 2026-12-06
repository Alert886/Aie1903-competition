"""DEV-only structural diagnostics; oracle columns are not deployable candidates."""
from pathlib import Path
import os, sys, json, hashlib, time
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['OMP_NUM_THREADS']='4'
sys.dont_write_bytecode=True
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.fft import dct

ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'lstm_scratch'))
from lstm_lab.core import Data,metrics,METRICS
DEV=[720,864,1008]
CURRENT=PROJECT/'accuracy_seed_next/runs/objective_blend/equal_average'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def vector(y,p):
    m=metrics(y,p);return np.array([m[k] for k in METRICS])
def gains(y,p,base):return 100*(1-vector(y,p)/vector(y,base))

def prefix_groups(history,k=8):
    """Fixed statistical grouping, not geography or future-value classification."""
    log=np.log1p(history);phase=np.arange(len(history))%288
    profile=np.stack([log[phase==i].mean(0) for i in range(288)])
    profile=profile-profile.mean(0);profile/=np.maximum(profile.std(0),.15)
    feature=profile.reshape(24,12,217).mean(1).T
    _,labels=kmeans2(feature,k,iter=50,minit='++',rng=np.random.default_rng(42))
    return labels

def aggregate_oracle(y,p,labels):
    """Impossible future total supplied only to quantify a correction direction."""
    q=p.copy()
    for group in np.unique(labels):
        ids=labels==group
        ratio=y[:,ids].sum(1)/p[:,ids].sum(1)
        q[:,ids]*=ratio[:,None]
    return q

def temporal_oracle(y,p,width=12):
    """First288 horizon points, leave step289 unchanged instead of exact singleton."""
    q=p.copy()
    for a in range(0,288,width):
        sl=slice(a,a+width);ratio=y[sl].sum(0)/p[sl].sum(0)
        q[sl]*=ratio
    return q

def main():
    result_path=ROOT/'diagnostics_development.json';assert not result_path.exists()
    data=Data();rows=[];aggregate={}
    registration={'created_unix':time.time(),'stage':'diagnosis_only_no_search_no_freeze',
        'source_sha256':sha(__file__),'data':data.fingerprint,'origins':DEV,
        'current_reference':CURRENT.relative_to(PROJECT).as_posix(),
        'baseline_hashes':{str(o):sha(CURRENT/f'{o}.npy') for o in DEV},
        'diagnostics':['normalized residual spectrum and rank','prefix profile8group aggregate error',
                       'impossible perfect network/group/hour totals at fixed25/100percent direction strength',
                       'prefix seasonal aggregate sanity check','five-metric directional conflicts',
                       'prefix full-vector availability and threshold uncertainty'],
        'oracle_warning':'Oracle total corrections use DEV future truth solely to measure structural opportunity. They are not forecasts, retained candidates, expected improvements or validation. No coefficients are fit.',
        'CONF_prediction_files_read':False,'historical_repeatedly_exposed':True,'independent_validation':False}
    write(ROOT/'diagnostic_protocol.json',registration)
    for o in DEV:
        history=data.values[:o];y=data.values[o:o+289];p=np.load(CURRENT/f'{o}.npy',allow_pickle=False)
        scale=history.mean(0);r=(y-p)/scale
        singular=np.linalg.svd(r,compute_uv=False);energy=singular**2
        dc=dct(r,axis=0,norm='ortho');de=dc**2
        groups=prefix_groups(history)
        altered=data.values.copy();altered[o:]=1e12
        assert np.array_equal(groups,prefix_groups(altered[:o]))
        preds={'oracle_network_total':aggregate_oracle(y,p,np.zeros(217,dtype=int)),
               'oracle_profile8_totals':aggregate_oracle(y,p,groups),
               'oracle_hour_totals':temporal_oracle(y,p,12)}
        opportunity={}
        for name,q in preds.items():
            for alpha in [.25,1.]:
                key=f'{name}_a{alpha}';v=gains(y,p+alpha*(q-p),p)
                opportunity[key]={'mean_gain_percent':float(v.mean()),'metric_gain_percent':dict(zip(METRICS,v.tolist()))}
                aggregate.setdefault(key,[]).append(v)
        # Independent group forecasting remains necessary: summing the current forecast alone adds no information.
        profile=np.stack([history[np.arange(len(history))%288==i].mean(0) for i in range(288)])
        season=profile[(o+np.arange(289))%288]
        group_checks=[]
        for labels,label in [(np.zeros(217,dtype=int),'network'),(groups,'profile8')]:
            actual=np.column_stack([y[:,labels==g].sum(1) for g in np.unique(labels)])
            base=np.column_stack([p[:,labels==g].sum(1) for g in np.unique(labels)])
            naive=np.column_stack([season[:,labels==g].sum(1) for g in np.unique(labels)])
            group_checks.append({'grouping':label,'current_aggregate_MAPE':float(100*np.mean(abs(base-actual)/actual)),
                 'arithmetic_seasonal_aggregate_MAPE':float(100*np.mean(abs(naive-actual)/actual)),
                 'current_aggregate_bias_percent':float(100*np.sum(base-actual)/actual.sum())})
        bins=np.digitize(p,[300000,1000000]);conditional=[]
        for k in range(3):
            mask=bins==k;yy=y[mask];pp=p[mask];ratio=yy/pp
            # Observed DEV distribution is explanatory, never a prediction-time label feature.
            conditional.append({'predicted_load_band':k,'count':int(mask.sum()),
                'true_over_prediction_quantiles':np.quantile(ratio,[.1,.25,.5,.75,.9]).tolist(),
                'true_ge_300000_probability':float(np.mean(yy>=300000)),
                'true_ge_1000000_probability':float(np.mean(yy>=1000000))})
        small_up=gains(y,p*1.001,p);small_down=gains(y,p*.999,p)
        rows.append({'origin':o,'baseline_metrics':metrics(y,p),
            'normalized_residual_rank_energy':{str(k):float(energy[:k].sum()/energy.sum()) for k in [1,2,8,16]},
            'normalized_residual_temporal_DCT_energy':{str(k):float(de[:k].sum()/de.sum()) for k in [1,8,24,48]},
            'prefix_group_counts':np.bincount(groups,minlength=8).tolist(),
            'prefix_group_labels_sha256':hashlib.sha256(groups.astype('<i8').tobytes()).hexdigest(),
            'prefix_group_invariance':True,'aggregate_sanity':group_checks,'oracle_opportunity':opportunity,
            'conditional_distribution_diagnostic':conditional,
            'scale_up_0_1_percent_metric_gain':dict(zip(METRICS,small_up.tolist())),
            'scale_down_0_1_percent_metric_gain':dict(zip(METRICS,small_down.tolist())),
            'matured_full289_vector_origin_count_step12_from288':len(np.arange(288,o-289+1,12)),
            'training_horizon_limit':'A complete label vector requires past_origin+289<=cutoff. Partial labels require per-step masking.'})
    summary={k:{'mean_gain_percent':float(np.mean(v)),
                'metric_gain_percent':dict(zip(METRICS,np.mean(v,axis=0).tolist())),
                'improved_origins':int(np.sum(np.mean(v,axis=1)>0))} for k,v in aggregate.items()}
    result={'protocol_sha256':sha(ROOT/'diagnostic_protocol.json'),'rows':rows,'oracle_opportunity_summary':summary,
        'CONF_read':False,'GPU_used':False,'new_candidate_created':False,
        'warning':'Oracle numbers are unattainable diagnostic directions using future DEV totals, not deployable results or a promised gain.'}
    write(result_path,result)
    print(json.dumps({'oracle_directions_not_results':summary,'rank8_energy':[r['normalized_residual_rank_energy']['8'] for r in rows],
                      'aggregate_sanity':[r['aggregate_sanity'] for r in rows]},ensure_ascii=False))

if __name__=='__main__':main()
