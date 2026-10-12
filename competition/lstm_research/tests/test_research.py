import unittest
from dataclasses import replace
import math
import tempfile
from pathlib import Path
import numpy as np
import torch
from research.common import Data,seed_all,seasonal
from research.model import Config,Forecaster,MatrixMemory,loss_fn
from research.data import Bank
from research.protocol import matrix

class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=Data(); torch.set_num_threads(2)
    def test_matrix_memory_matches_sequential_definition(self):
        seed_all(42); layer=MatrixMemory(16); x=torch.randn(2,7,16)
        actual=layer(x)
        q,k,v=layer.qkv(x).reshape(2,7,3,4,4).permute(2,0,3,1,4).unbind(0)
        ig,fg=layer.gates(x).reshape(2,7,2,4).permute(2,0,3,1).unbind(0)
        memory=torch.zeros(2,4,4,4); normalizer=torch.zeros(2,4,4); pieces=[]
        for t in range(7):
            f=fg[:,:,t].sigmoid(); i=ig[:,:,t].exp(); key=k[:,:,t]/math.sqrt(4)
            memory=f[:,:,None,None]*memory+i[:,:,None,None]*key[:,:,:,None]*v[:,:,t,None,:]
            normalizer=f[:,:,None]*normalizer+i[:,:,None]*key
            numerator=(q[:,:,t,None,:] @ memory).squeeze(-2)
            divisor=(q[:,:,t]*normalizer).sum(-1).abs().clamp_min(1)
            pieces.append(numerator/divisor[:,:,None])
        expected=torch.stack(pieces,dim=1).reshape(2,7,16)
        expected=layer.proj(expected*torch.sigmoid(layer.output_gate(x)))
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-5)
        actual.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters()))
    def test_all_search_configs_have_valid_shapes(self):
        seed_all(42)
        for original in matrix():
            cfg=replace(original,hidden=16,layers=1)
            bank=Bank(self.data,720,cfg,'cpu'); batch=bank.batch(torch.arange(2))
            model=Forecaster(cfg)
            prediction=model(batch)
            self.assertEqual(prediction.shape,(2,289),cfg.name)
            objective=loss_fn(prediction,batch,cfg,bank.scales)
            objective.backward(); self.assertTrue(torch.isfinite(objective),cfg.name)
    def test_future_changes_do_not_reach_training_or_prediction(self):
        cfg=Config(hidden=16,layers=1)
        a=Data(); b=Data(); b.values[720:]=1e15
        first=Bank(a,720,cfg,'cpu'); second=Bank(b,720,cfg,'cpu')
        self.assertEqual(first.scaler,second.scaler)
        for predict in [False,True]:
            one=first.batch(torch.arange(4),predict); two=second.batch(torch.arange(4),predict)
            for key in one: torch.testing.assert_close(one[key],two[key],rtol=0,atol=0)
    def test_prediction_289_and_training_boundary(self):
        cfg=Config(hidden=16,layers=1)
        bank=Bank(self.data,1728,cfg,'cpu',prediction_only=True)
        b=bank.batch(torch.arange(217),True)
        np.testing.assert_allclose(b['base'].numpy().T,np.log1p(seasonal(self.data.values,1728)),rtol=1e-6)
        self.assertEqual(b['future'].shape,(217,289,3))
        train_bank=Bank(self.data,720,cfg,'cpu')
        self.assertLessEqual(max(train_bank.origins)+289,720)
    def test_small_batch_overfit_and_reload(self):
        seed_all(42); cfg=Config(hidden=16,layers=1,dropout=0.,seasonal=False,spatial=False)
        bank=Bank(self.data,720,cfg,'cpu'); batch=bank.batch(torch.arange(4))
        model=Forecaster(cfg); opt=torch.optim.AdamW(model.parameters(),lr=.01)
        first=float(loss_fn(model(batch),batch,cfg,bank.scales).detach())
        for _ in range(80):
            opt.zero_grad(); loss=loss_fn(model(batch),batch,cfg,bank.scales); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        last=float(loss_fn(model(batch),batch,cfg,bank.scales).detach())
        self.assertLess(last,.2*first)
        model.eval(); restored=Forecaster(cfg).eval(); restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(model(batch),restored(batch),rtol=0,atol=0)
    def test_exact_resume_and_cache_scope_guard(self):
        from research.train import train
        cfg=Config(name='resume_test',hidden=16,layers=1,spatial=False,batch_size=8)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            train(self.data,cfg,720,root/'full','cpu',2,max_batches=1)
            train(self.data,cfg,720,root/'resume','cpu',1,max_batches=1)
            train(self.data,cfg,720,root/'resume','cpu',2,max_batches=1)
            a=torch.load(root/'full/last.pt',weights_only=True); b=torch.load(root/'resume/last.pt',weights_only=True)
            for key in a['state_dict']: torch.testing.assert_close(a['state_dict'][key],b['state_dict'][key],rtol=0,atol=0)
            with self.assertRaises(ValueError): train(self.data,cfg,864,root/'resume','cpu',2,max_batches=1)
            with self.assertRaises(ValueError): train(self.data,cfg,720,root/'resume','cpu',2,max_batches=None)
    def test_final_fit_never_reads_audit_truth(self):
        from research.train import train
        cfg=Config(name='audit_boundary',hidden=16,layers=1,spatial=False,batch_size=4)
        data=Data(); data.values[1439:]=np.nan
        with tempfile.TemporaryDirectory() as tmp:
            s=train(data,cfg,1439,Path(tmp)/'run','cpu',1,fixed=True,max_batches=1)
            self.assertIsNone(s['scores'])

if __name__=='__main__': unittest.main()
