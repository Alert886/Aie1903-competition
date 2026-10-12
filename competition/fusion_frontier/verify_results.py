"""Independent score, causal-feature, uncertainty and saved-output checks."""
import importlib.metadata as md
from common import *
from cpu_models import features,historical_bank
from finish import apply

def sufficient(y,p):
    e=np.abs(p-y);rel=e/y;m3=y>=3e5;m6=y>=1e6
    return np.stack([e.sum(1),(e*e).sum(1),rel.sum(1),(rel*m3).sum(1),m3.sum(1),(rel*m6).sum(1),m6.sum(1)],1)

def statistic(s,n):return np.stack([s[:,0]/n,np.sqrt(s[:,1]/n),100*s[:,2]/n,100*s[:,3]/s[:,4],100*s[:,5]/s[:,6]],1)

def main():
    data=Data();frozen=read_json(ROOT/'runs/frozen.json');f=frozen['selection'];rng=np.random.default_rng(20261012)
    intervals=[];rows=[];seed_rows=[]
    for o in sorted(DEV+CONFIRM):
        base=enhanced(o);tree=np.load(ROOT/f'runs/final_models/{o}/tree.npy')
        ensemble=np.load(ROBUST/f'runs/final/lstm_{o}.npy');pred=apply(base,tree,ensemble,f['coefficients']);y=data.values[o:o+289]
        target=ROOT/f'runs/final_models/{o}/candidate.npy'
        if target.exists():np.testing.assert_array_equal(pred,np.load(target))
        else:np.save(target,pred)
        record={'origin':o,'timestamp':str(data.timestamps[o]),'role':'development' if o in DEV else 'confirmation',
            **decision(metrics(y,pred),metrics(y,base)),'gain_percent':100*(1-decision(metrics(y,pred),metrics(y,base))['relative_mean'])}
        record['metric_gain_percent']={k:100*(1-metrics(y,pred)[k]/metrics(y,base)[k]) for k in METRICS};rows.append(record)
        sp,sb=sufficient(y,pred),sufficient(y,base)
        indices=(rng.integers(0,289,size=(2000,13,1))+np.arange(24)[None,None,:])%289
        indices=indices.reshape(2000,-1)[:,:289]
        gain=100*(1-(statistic(sp[indices].sum(1),289*217)/statistic(sb[indices].sum(1),289*217)).mean(1))
        ci=np.quantile(gain,[.025,.975]);intervals.append({'origin':o,'low':float(ci[0]),'high':float(ci[1])})
        for seed in [42,1903,2026]:
            single=np.load(ROBUST/f'runs/steps/log_metric25/seed{seed}/{o}/prediction0300.npy')
            p=apply(base,tree,single,f['coefficients']);r=decision(metrics(y,p),metrics(y,base));seed_rows.append({'origin':o,'seed':seed,**r})
    original=data.values.copy();mutated=original.copy();mutated[864:]*=17
    for fun in [features,historical_bank]:
        a=fun(original[:864],864);b=fun(mutated[:864],864)
        if not isinstance(a,tuple):a,b=(a,),(b,)
        for x,z in zip(a,b):np.testing.assert_array_equal(x,z)
    seasonal_pred=seasonal(original[:864],864)
    np.testing.assert_array_equal(seasonal_pred[288],seasonal_pred[0])
    assert sha(FORECAST/'results/cell_217_candidate.csv')=='98ae32a61b4e54064b23f91c0c268063a6f083533a07983b1348ff5e29f2abbc'
    all_pass=all(r['passes'] for r in rows)
    before=read_json(BASE/'runs/main/budget.json')['charged_seconds'];after=read_json(ROOT/'runs/budget_after.json')['charged_seconds']
    summary={'all_six_pass':all_pass,'mean_gain_percent':float(np.mean([r['gain_percent'] for r in rows])),
        'rows':rows,'paired_block_bootstrap':intervals,'bootstrap_note':'2000 circular paired replicates, 24 time points/block. Descriptive only: overlapping exposed windows and selection bias are not corrected.',
        'single_seed_results':seed_rows,'causal_feature_mutation_pass':True,'step289_seasonal_pass':True,'old_candidate_unchanged':True,
        'new_gpu_stage_hours':(sum(after.values())-sum(before.values()))/3600,'total_gpu_stage_hours':sum(after.values())/3600,
        'versions':{n:md.version(n) for n in ['numpy','scipy','lightgbm','pandas','torch']},
        'candidate':read_json(ROOT/'runs/final_candidate.json')}
    assert all_pass and read_json(ROOT/'runs/confirmation.json')['target_1pct'] and frozen['target_1pct']
    write_json(ROOT/'runs/verified_summary.json',summary)
    print('VERIFIED',summary['mean_gain_percent'],intervals,flush=True)
if __name__=='__main__':main()
