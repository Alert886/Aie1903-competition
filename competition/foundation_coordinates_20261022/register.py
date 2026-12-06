"""Register finite candidates and validate reversible history transforms."""
import time
import numpy as np
import common as c

def main():
    old=c.read(c.P/'complementary_groups_20261020/protocol.json')
    spec=dict(created_unix=time.time(),hypothesis='Forecast in complete decorrelated coordinates, then invert; frozen Toto is not rotation equivariant.',
        main=['pca'],controls=['identity','haar','calibration'],native_methods=c.METHODS,
        development=c.DEV,confirmation=c.CONF,context=576,horizon=289,rank=217,
        normalization='Prefix per-cell raw mean/std; std floor 1; no whitening or truncation.',
        random_seed=42,median_semantics='Inverse of marginal medians is a point heuristic, not an original-space quantile.',
        correction='clip(new native point minus raw joint point, -0.5*current, 0.5*current)',
        fits=24,protected_subsets=c.EXCLUDES,bounds=[[0,1],[-.005,.005]],
        acceptance='>=4 mean improvements, >half windows improve, mean ratio<1, max individual ratio<=1.02; strict tolerance 1e-8.',
        selection='PCA must exceed eligible identity, Haar and calibration control gains; at most two preordered DEV candidates; no CONF retuning.',
        checkpoint=old['checkpoint'],model_source_sha256=old['model_source_sha256'],
        joint_cache_sha256={str(o):c.sha(c.P/f'foundation_subspace_20261020/runs/native/joint/{o}.npy') for o in c.DEV},
        historical_exploration=True,blind_test=False,
        references=['https://arxiv.org/abs/2401.00230','https://proceedings.mlr.press/v306/li26bu.html','https://github.com/DataDog/toto/tree/main/toto2'])
    c.write(c.ROOT/'protocol.json',spec)
    sources=[c.ROOT/n for n in ['common.py','register.py','native.py','fit.py']]
    sources += [c.P/'mechanism_round_20261020'/n for n in ['evaluation.py','baseline_registration.json']]
    sources += [c.P/'lstm_scratch/lstm_lab/core.py']
    c.write(c.ROOT/'source_registration.json',dict(protocol_sha256=c.sha(c.ROOT/'protocol.json'),sources={p.relative_to(c.P).as_posix():c.sha(p) for p in sources}))
    data=c.ev.Data()
    checks=[]
    for o in c.DEV:
        for m in c.METHODS:
            x,state=c.transform(data.values,o,m)
            poison=data.values.copy();poison[o:]=1e15
            for v in [poison,data.values[:o]]:
                xx,ss=c.transform(v,o,m)
                np.testing.assert_array_equal(x,xx)
                for key in state:np.testing.assert_array_equal(state[key],ss[key])
            np.testing.assert_allclose(state['basis'].T@state['basis'],np.eye(217),atol=1e-12,rtol=0)
            recovered=x.T.astype(float)@state['basis'].T*state['scale']+state['mean']
            err=float(abs(recovered-data.values[o-576:o]).max())
            relative=float(np.max(abs(recovered-data.values[o-576:o])/np.maximum(1,abs(data.values[o-576:o]))))
            normalized=float(np.max(abs(recovered-data.values[o-576:o])/state['scale']))
            assert normalized<2e-6
            folder=c.ROOT/f'runs/transforms/{m}';folder.mkdir(parents=True,exist_ok=True)
            np.savez(folder/f'{o}.npz',**state,x=x)
            checks.append(dict(origin=o,method=m,max_abs_reconstruction=err,max_relative_reconstruction=relative,max_std_normalized_reconstruction=normalized,prefix_equal=True,future_poison_equal=True))
    c.write(c.ROOT/'cpu_checks.json',dict(passed=True,checks=checks,data=data.fingerprint,CONF_read=False))
    print('COORDINATE_REGISTERED',flush=True)

if __name__=='__main__':main()
