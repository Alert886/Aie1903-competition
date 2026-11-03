import unittest
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
import round36_robust as r
import round36_compact as c
from round33_protocol import data,ALL,H,read


class RobustGateTests(unittest.TestCase):
    def test_risk_gradient(self):
        rng=np.random.default_rng(42);y=rng.uniform(.01,4,50);b=rng.uniform(.01,4,50)
        d=rng.normal(size=(50,6))*.05;w=rng.uniform(0,.1,6)
        for i in range(3):
            err=check_grad(lambda w:r.risks(y,b,d,w)[0][i],lambda w:r.risks(y,b,d,w)[1][i],w)
            self.assertLess(err,1e-6)

    def test_causal_fit_and_saved_replay(self):
        y,_,_=data();_,b,ex=r.inputs();o=1439
        for module,method in [(r,'flow_worst_day'),(c,'compact_mape')]:
            p,rec=module.gate(y,o,b,ex,method)
            changed=y.copy();changed[o:]=1e12
            q,other=module.gate(changed,o,b,ex,method)
            np.testing.assert_array_equal(p,q);self.assertEqual(rec,other)
            saved=read(module.OUT/method/f'model_{o}.json')
            self.assertEqual(saved['training_origins'],rec['training_origins'])
            self.assertTrue(all(s+H<=o for s in rec['training_origins']))
            views=ex[o] if module is r else c.views(b[o],ex[o],method)
            design=r.basis(b[o],views,'flow_safe');replay=b[o].copy()
            for g in saved['groups']:
                cells=g['excluded_cells'];w=np.array(g['model']['weights'])
                replay[:,cells]+=1e6*(design[:,cells]@w)
            np.testing.assert_allclose(p,replay,rtol=1e-8,atol=.01)
            np.testing.assert_allclose(replay,np.load(module.OUT/method/f'prediction_{o}.npy'),rtol=1e-12,atol=1e-7)

    def test_all_formal_models_constraints_and_csv(self):
        y,_,template=data();_,base,ex=r.inputs();o=1728
        for module in [r,c]:
            for method in module.METHODS:
                rec=read(module.OUT/method/f'model_{o}.json')
                for group in rec['groups']:
                    mask=np.ones(30,dtype=bool);mask[group['excluded_cells']]=False
                    w=np.array(group['model']['weights'])
                    self.assertTrue((w>=-1e-10).all())
                    for s in rec['training_origins']:
                        v=ex[s] if module is r else c.views(base[s],ex[s],method)
                        mode=method if module is r else 'flow_safe'
                        d=r.basis(base[s],v,mode)[:,mask].reshape(-1,len(w))
                        b=base[s][:,mask].ravel()/1e6;yy=y[s:s+H,mask].ravel()/1e6
                        scores=r.risks(yy,b,d,w)[0];ref=r.risks(yy,b,d,np.zeros_like(w))[0]
                        self.assertTrue(np.all(scores/ref<=1+1e-7))
                        self.assertTrue((w.reshape(-1,v.shape[-1]).sum(1)<=1+1e-7).all())
                paths=list(module.OUT.glob(f'*_{method}_RESEARCH.csv'));self.assertEqual(len(paths),1)
                frame=pd.read_csv(paths[0]);self.assertEqual(frame.shape,(289,31));self.assertEqual(list(frame),list(template))
                self.assertTrue(frame.iloc[:,0].equals(template.iloc[:,0]));a=frame.iloc[:,1:].to_numpy()
                self.assertTrue(np.isfinite(a).all() and (a>=0).all())
                np.testing.assert_allclose(a,np.load(module.OUT/method/f'prediction_{o}.npy'),rtol=1e-10,atol=1e-8)


if __name__=='__main__':unittest.main()
