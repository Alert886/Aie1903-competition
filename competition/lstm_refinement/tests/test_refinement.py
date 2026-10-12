import unittest,tempfile
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from research.common import Data,seed_all,seasonal,PREVIOUS
from research.model import Config,Forecaster,loss_fn
from research.data import Bank
from research.protocol import matrix

class RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=Data(); torch.set_num_threads(2)
    def test_search_configs_gradients(self):
        for original in matrix():
            cfg=replace(original,hidden=16,layers=1)
            bank=Bank(self.data,720,cfg,'cpu')
            b=bank.batch(torch.tensor([0,217,bank.size-1]))
            model=Forecaster(cfg); pred=model(b); loss=loss_fn(pred,b,cfg,bank.scales)
            self.assertEqual(pred.shape,(3,289))
            loss.backward(); self.assertTrue(torch.isfinite(loss),cfg.name)
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()),cfg.name)
    def test_partial_coverage_and_unknown_gradient(self):
        cfg=Config(hidden=16,layers=1,partial_targets=True,loss='pinball',metric_weight=.5)
        bank=Bank(self.data,720,cfg,'cpu')
        self.assertEqual(bank.origins[-1],714)
        old=Bank(self.data,720,replace(cfg,partial_targets=False),'cpu')
        self.assertGreater(bank.size,old.size)
        b=bank.batch(torch.tensor([bank.size-1,0]))
        self.assertEqual(int(b['mask'][0].sum()),6)
        pred=torch.randn(2,289,requires_grad=True)+14
        pred.retain_grad(); loss=loss_fn(pred,b,cfg,bank.scales); loss.backward()
        self.assertTrue((pred.grad[~b['mask']]==0).all())
        poisoned={k:v.clone() for k,v in b.items()}
        poisoned['ylog'][~b['mask']]=1e12; poisoned['y'][~b['mask']]=1e12
        torch.testing.assert_close(loss_fn(pred,poisoned,cfg,bank.scales),loss,rtol=0,atol=0)
        coverage=torch.zeros(289)
        for start in range(0,bank.size,217):
            batch=bank.batch(torch.tensor([start]))
            coverage+=(batch['mask']*batch['weight']).squeeze()
        torch.testing.assert_close(coverage,torch.full_like(coverage,len(bank.origins)),rtol=1e-6,atol=1e-4)
    def test_no_future_data_in_bank_or_prediction(self):
        cfg=Config(hidden=16,layers=1,partial_targets=True,seasonal_context=True)
        a=Data(); b=Data(); b.values[720:]=1e15
        first=Bank(a,720,cfg,'cpu'); second=Bank(b,720,cfg,'cpu')
        self.assertEqual(first.scaler,second.scaler); self.assertEqual(first.scales,second.scales)
        for predict in [False,True]:
            ix=torch.tensor([0,1,216]) if predict else torch.tensor([0,first.size-1])
            one=first.batch(ix,predict); two=second.batch(ix,predict)
            for key in one: torch.testing.assert_close(one[key],two[key],rtol=0,atol=0)
            seed_all(42); model=Forecaster(cfg).eval()
            torch.testing.assert_close(model(one),model(two),rtol=0,atol=0)
    def test_seasonal_289_uses_observed_lag(self):
        cfg=Config(hidden=16,layers=1,partial_targets=True,seasonal_context=True)
        bank=Bank(self.data,720,cfg,'cpu',prediction_only=True)
        b=bank.batch(torch.arange(217),True)
        np.testing.assert_allclose(b['base'].numpy().T,np.log1p(seasonal(self.data.values,720)),rtol=1e-6)
        expected=(np.log1p(self.data.values[432])-np.asarray(bank.scaler['mean']))/np.asarray(bank.scaler['std'])
        np.testing.assert_allclose(b['season_features'][:,-1,2].numpy(),expected,rtol=1e-5,atol=1e-5)
    def test_small_batch_learns_and_reload(self):
        seed_all(42)
        cfg=Config(hidden=16,layers=1,partial_targets=True,seasonal_context=True,seasonal=False,dropout=0,loss='pinball',spatial=False)
        bank=Bank(self.data,720,cfg,'cpu'); b=bank.batch(torch.tensor([0,1,bank.size-1]))
        model=Forecaster(cfg); opt=torch.optim.AdamW(model.parameters(),lr=.01)
        first=float(loss_fn(model(b),b,cfg,bank.scales).detach())
        for _ in range(60):
            opt.zero_grad(); loss=loss_fn(model(b),b,cfg,bank.scales); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
        self.assertLess(float(loss_fn(model(b),b,cfg,bank.scales).detach()),.4*first)
        model.eval(); new=Forecaster(cfg).eval(); new.load_state_dict(model.state_dict())
        torch.testing.assert_close(model(b),new(b),rtol=0,atol=0)
    def test_resume_and_fixed_history_boundary(self):
        from research.train import train
        cfg=Config(name='resume',hidden=16,layers=1,spatial=False,batch_size=4,partial_targets=True,loss='pinball')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            train(self.data,cfg,720,root/'one','cpu',2,max_batches=1)
            train(self.data,cfg,720,root/'two','cpu',1,max_batches=1)
            train(self.data,cfg,720,root/'two','cpu',2,max_batches=1)
            a=torch.load(root/'one/last.pt',weights_only=True); b=torch.load(root/'two/last.pt',weights_only=True)
            for key in a['state_dict']: torch.testing.assert_close(a['state_dict'][key],b['state_dict'][key],rtol=0,atol=0)
            with self.assertRaises(ValueError): train(self.data,cfg,864,root/'two','cpu',2,max_batches=1)
            poisoned=Data(); poisoned.values[1439:]=np.nan
            s=train(poisoned,cfg,1439,root/'fixed','cpu',1,fixed=True,max_batches=1)
            self.assertIsNone(s['scores'])

if __name__=='__main__': unittest.main()
