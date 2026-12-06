"""Independent quadrature, weighted-prior oracle, and checkpoint replay checks."""
from round10_toto_tail import *
from scipy.integrate import quad
from scipy.special import ndtr
import argparse

def main(weights=False):
    checks=[]
    for mu,sd in [(1.,.5),(5.,2.),(8.,3.),(0.,5.)]:
        p=float(decide(np.array(mu),np.array(sd),1.,0.))
        def objective(a):
            return quad(lambda z:abs(a*np.exp(-z)-1)*np.exp(-.5*((z-mu)/sd)**2)/(sd*np.sqrt(2*np.pi)*ndtr(mu/sd)),
                0,max(30,mu+12*sd),points=[np.log(a)],epsabs=1e-8)[0]
        risk=objective(p);near=[objective(max(1,p*.9)),objective(p*1.1)];assert all(x>=risk-1e-7 for x in near)
        checks.append(dict(mu=mu,sigma=sd,prediction=p,expected_relative_error=risk,nearby=near))
    result=dict(tail_quadrature=checks,positive_support=1.,source=sha(__file__))
    if weights:
        import torch
        import scratch_core as core
        from round10_mape import Model,risk_prior,infer
        core.runtime(42);torch.use_deterministic_algorithms(True)
        device='cuda' if torch.cuda.is_available() else 'cpu';rng=np.random.default_rng(42)
        raw=rng.integers(0,20,(600,3)).astype(float);raw[:,2]=0;prior=risk_prior(torch.tensor(raw,device=device),576).cpu().numpy()
        def median(v,w):
            order=np.argsort(v);v=v[order];w=w[order]
            if w.sum()==0:return 1.
            return max(1,float(v[min(np.searchsorted(w.cumsum(),w.sum()/2,side='left'),len(v)-1)]))
        for h in [0,72,288]:
            for c in range(3):
                v=raw[:576,c];w=np.divide(1,v,out=np.zeros_like(v),where=v>0);anchor=median(v,w)
                distance=abs(np.arange(576)%288-(576+h)%288);distance=np.minimum(distance,288-distance)
                expected=median(np.r_[v,anchor],np.r_[w*np.maximum(1-distance/37,0),16/anchor if (v>0).any() else 0])
                assert abs(float(prior[c,h])-expected)<1e-6
        replays=[];d=Data()
        for o,seed in [(576,42),(1728,42),(1728,1903),(1728,2026)]:
            step=250 if o<1008 else 1500;folder=OUT/f'lstm/floor_exp/s{seed}/{o}'
            checkpoint=torch.load(folder/f'step{step}.pt',weights_only=True,map_location=device);cfg=core.Config(**checkpoint['config'])
            model=Model(cfg,'floor_exp').to(device);model.load_state_dict(checkpoint['state_dict']);bank=core.Bank(d,o,cfg,device,training=False)
            pred=infer(model,bank);saved=np.load(folder/f'prediction{step}.npy')
            if device=='cuda':np.testing.assert_array_equal(pred,saved)
            else:np.testing.assert_allclose(pred,saved,rtol=2e-5,atol=.02)
            if o==576:
                changed=Data();changed.values[o:]=1e12
                np.testing.assert_array_equal(pred,infer(model,core.Bank(changed,o,cfg,device,training=False)))
            replays.append(dict(origin=o,seed=seed,max_difference=float(abs(pred-saved).max())))
        result.update(weight_replay=replays,device=device,prior_matches_numpy_oracle=True,model_future_invariance=True)
    write(OUT/('verification_weights.json' if weights else 'verification.json'),result)
    print('CHECKS10_FINAL passed',weights,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--weights',action='store_true');args=parser.parse_args();main(args.weights)
