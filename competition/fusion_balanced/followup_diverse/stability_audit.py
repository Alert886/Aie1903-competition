"""Diagnostic only: no refitting or seed selection after confirmation."""
import numpy as np
import diverse_run as run
b=run.b;ROOT=run.ROOT


def main():
    frozen=b.read(ROOT/'runs/frozen.json')
    recipe=next(r for r in frozen['selected'] if r['name']=='linear_l1_l7_n150_joint5')
    rows=[];hashes={};all_ps={}
    for seed in [42,1903,2026]:
        predictions={};hashes[str(seed)]={}
        for o in b.ALL+[1728]:
            source=b.NEXT/f'runs/neural/{b.NEURAL}/seed{seed}/{o}/prediction0600.npy'
            hashes[str(seed)][str(o)]=b.sha(source);neural=np.load(source)
            base,d,names,count=run.design(recipe['branch'],recipe['structure'],o)
            assert names[5:10]==[f'neural_load{i}' for i in range(5)]
            delta=np.expm1(np.log1p(base)+np.clip(np.log1p(neural)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
            d[...,5:10]=delta[...,None]*b.hats(base)
            p=np.maximum(base+d@np.array(recipe['coefficients']),0);predictions[o]=p
            dest=ROOT/f'runs/seed_sensitivity/{seed}/{o}.npy';dest.parent.mkdir(parents=True,exist_ok=True);np.save(dest,p)
            if seed==42:assert np.array_equal(p,run.predict(recipe,o))
        report=b.report(predictions,b.ALL);rows.append({'seed':seed,**report});all_ps[seed]=predictions
        print('SEED',seed,'baseline5',report['baseline']['all_five'],'baseline4',report['baseline']['four_each'],
              'mean',report['baseline']['mean_gain_percent'],'weakest',report['baseline']['weakest_gain_percent'],flush=True)
    avg={o:np.mean([all_ps[s][o] for s in [42,1903,2026]],axis=0) for o in b.ALL+[1728]}
    rows.append({'seed':'equal_average_diagnostic_only',**b.report(avg,b.ALL)})
    b.write(ROOT/'runs/seed_sensitivity.json',{'recipe':recipe['name'],'selection_unchanged_seed':42,
        'method':'Frozen tree and coefficients unchanged. Reused LSTM seeds and their prediction average are sensitivity diagnostics, not newly selected recipes.',
        'source_sha256':b.sha(__file__),'input_sha256':hashes,'results':rows})


if __name__=='__main__':main()
