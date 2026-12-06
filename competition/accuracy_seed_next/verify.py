"""Check arbitrary-fold gradients and frozen-cache prefix invariance before search."""
import seed_run as run
import numpy as np
c=run.c
run.guard();data=c.Data();records=[]
for origins,seeds in [(c.DEV[:2],['mean']),(c.DEV,c.SEEDS)]:
    indexes=[(seed,o) for seed in seeds for o in origins]
    design=[run.design(o,'seed_only',1,seed) for seed,o in indexes]
    base=np.stack([r[0] for r in design]);d=np.stack([r[1] for r in design]);y=np.stack([data.values[o:o+289] for _,o in indexes])
    reference=np.array([[c.metrics(y[i],base[i])[k] for k in c.METRICS] for i in range(len(y))])
    score=c.Scores(y,base,d,reference);x=np.linspace(.001,.002,d.shape[-1]);ratios,gradient=score(x)
    predictions=base+d@x
    direct=np.array([[c.metrics(y[i],predictions[i])[k] for k in c.METRICS] for i in range(len(y))])/reference
    np.testing.assert_allclose(ratios,direct,rtol=1e-12)
    errors=[]
    for j in [0,len(x)-1]:
        # Absolute loss is nonsmooth at zero: keep the difference inside one
        # linear region. A 1e-7 step crossed one residual in the 12-fold case.
        residual=score.base+score.d@x-score.y
        size=1e-7;crossings=[]
        while True:
            count=int((abs(residual)<=abs(score.d[...,j]*size)).sum())
            crossings.append({'step':size,'crossings':count})
            if count==0:break
            size/=10
            assert size>=1e-9, 'Choose another interior point, not a looser tolerance'
        step=np.zeros_like(x);step[j]=size
        numeric=(score(x+step)[0]-score(x-step)[0])/(2*size)
        np.testing.assert_allclose(gradient[...,j],numeric,atol=2e-6,rtol=1e-4)
        errors.append({'column':j,'max_error':float(np.max(np.abs(gradient[...,j]-numeric))),
                       'finite_difference_steps':crossings})
    records.append({'scenarios':len(y),'canonical_metric_max_difference':float(np.max(abs(ratios-direct))),'gradient_max_errors':errors})
for o in c.DEV:
    changed=data.values.copy();changed[o:]*=101
    left=run.design(o,'diverse',5,history=data.values[:o]);right=run.design(o,'diverse',5,history=changed[:o])
    np.testing.assert_array_equal(left[1],right[1])
c.write(c.ROOT/'runs/verification.json',{'records':records,'prefix_invariance':True,
    'boundary':'No new training or lag features in this branch; expert arrays immutable and their source prefix audits retained. All289 outputs use known forecast lead/load, no future observations.',
    'source_sha256':c.sha(__file__)})
print('SEED_VERIFIED',records)
