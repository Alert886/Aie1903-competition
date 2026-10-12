import unittest
from dataclasses import replace
import numpy as np
import torch
from research.common import Data,seasonal,seed_all
from research.data import Bank,encode,available_seasonal
from research.model import Config,decode,Forecaster,loss_fn

class Round4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=Data(); torch.set_num_threads(2)
    def test_transform_roundtrip(self):
        raw=np.array([[0.,1.,3e5],[10.,1e6,1e8]])
        scale=np.array([1.,100.,5e5])
        for kind in ['log1p','sqrt','asinh']:
            cfg=Config(transform=kind)
            actual=decode(torch.tensor(encode(raw,kind,scale).T),{'transform_scale':torch.tensor(scale)},cfg).numpy().T
            np.testing.assert_allclose(actual,raw,rtol=1e-12,atol=1e-8)
    def test_early_window_boundaries_and_historical_fallback(self):
        raw=self.data.values
        for origin in [96,144,288,720]:
            base=available_seasonal(raw,origin)
            changed=raw.copy(); changed[origin:]=1e18
            np.testing.assert_array_equal(base,available_seasonal(changed,origin))
            if origin>=288: np.testing.assert_array_equal(base,seasonal(raw,origin))
            else:
                np.testing.assert_allclose(base[0],np.exp(np.log(raw[:origin]).mean(0)))
                np.testing.assert_allclose(base[288-origin],raw[0])
                # At h=288, origin is unobserved: no accidentally used lag 288.
                np.testing.assert_allclose(base[-1],np.exp(np.log(raw[:origin]).mean(0)))
        cfg=Config(lookback=144,early_windows=True,partial_targets=True,stride=3,seasonal=False)
        early=Bank(self.data,720,cfg,'cpu'); control=Bank(self.data,720,replace(cfg,early_windows=False),'cpu')
        self.assertEqual(early.origins[0],144); self.assertEqual(control.origins[0],288)
        b=early.batch(torch.tensor([0,early.size-1]))
        self.assertEqual(int(b['mask'][1].sum()),3)
        np.testing.assert_array_equal(b['y'][0].numpy(),raw[144:433,0].astype('float32'))
        self.assertEqual(early.size-control.size,48*217)
    def test_transform_scaler_and_missing_labels_are_prefix_only(self):
        for transform in ['log1p','sqrt','asinh']:
            cfg=Config(hidden=16,layers=1,lookback=144,early_windows=True,partial_targets=True,transform=transform,loss='pinball',metric_weight=.25,seasonal=False)
            changed=Data(); changed.values[720:]=np.nan
            a=Bank(self.data,720,cfg,'cpu'); b=Bank(changed,720,cfg,'cpu')
            self.assertEqual(a.scaler,b.scaler); self.assertEqual(a.scales,b.scales)
            for predict in [False,True]:
                ix=torch.tensor([0,216]) if predict else torch.tensor([0,a.size-1])
                first=a.batch(ix,predict); second=b.batch(ix,predict)
                for k in first: torch.testing.assert_close(first[k],second[k],rtol=0,atol=0)
            batch=a.batch(torch.tensor([0,a.size-1])); pred=batch['yencoded'].clone().detach().requires_grad_(True)
            loss=loss_fn(pred,batch,cfg,a.scales); loss.backward()
            self.assertTrue((pred.grad[~batch['mask']]==0).all())
            poisoned={k:v.clone() for k,v in batch.items()}
            poisoned['yencoded'][~batch['mask']]=1e12; poisoned['y'][~batch['mask']]=1e12
            torch.testing.assert_close(loss_fn(pred,poisoned,cfg,a.scales),loss,rtol=0,atol=0)
            if transform=='asinh': np.testing.assert_array_equal(a.scaler['transform_scale'],np.median(self.data.values[:720],axis=0))
            with self.assertRaises(ValueError): Bank(self.data,720,replace(cfg,transform='sqrt' if transform!='sqrt' else 'asinh'),'cpu',a.scaler)

if __name__=='__main__': unittest.main()
