import tempfile
import unittest
from pathlib import Path
import importlib.util
import numpy as np
import torch
from torch.utils.data import DataLoader
from lstm_lab.core import Data,seasonal,metrics,DEV,AUDIT,HORIZON,read_json,Budget,BudgetExceeded,write_json
from lstm_lab.model import Config,Windows,ForecastNet,objective
from lstm_lab.engine import seed_all,train,checkpoint_prediction,training_scales
from lstm_lab.external import calibration

class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.data=Data(); torch.set_num_threads(2)
    def test_time_grid_and_audit_separation(self):
        self.assertEqual(self.data.values.shape,(1728,217))
        self.assertLess(max(DEV)+288,AUDIT)
        self.assertEqual(str(self.data.timestamps[AUDIT]),'2024-12-05 22:55:00')
    def test_last_horizon_uses_observed_lag576(self):
        y=self.data.values
        p=seasonal(y,1728,'naive')
        np.testing.assert_array_equal(p[-1],y[1440])
        np.testing.assert_array_equal(p[0],y[1440])
    def test_future_mutation_cannot_change_features_or_predictions(self):
        seed_all(42); cfg=Config(model='enhanced',hidden=8,lookback=144)
        a=self.data.values.copy(); b=a.copy(); b[864:]=1e15
        d1=Windows(a,self.data.clock,864,cfg); d2=Windows(b,self.data.clock,864,cfg)
        self.assertEqual(d1.scaler,d2.scaler)
        self.assertLessEqual(max(d1.origins)+HORIZON,864)
        for index in [0,len(d1)//2,len(d1)-1]:
            for key in d1[index]: np.testing.assert_array_equal(d1[index][key],d2[index][key])
        p1=Windows(a,self.data.clock,864,cfg,True,d1.scaler)
        p2=Windows(b,self.data.clock,864,cfg,True,d1.scaler)
        model=ForecastNet(cfg).eval()
        with torch.no_grad():
            x=model(next(iter(DataLoader(p1,batch_size=8))))
            z=model(next(iter(DataLoader(p2,batch_size=8))))
        torch.testing.assert_close(x,z,rtol=0,atol=0)
    def test_masks_and_existing_metric_parity(self):
        y=self.data.values[864:1153]; p=seasonal(self.data.values,864)
        fixture=read_json(Path(__file__).parent/'legacy_metric_fixture.json')
        self.assertEqual(fixture['data'],self.data.fingerprint)
        expected=fixture['scores']; result=metrics(y,p)
        for k,v in result.items(): self.assertAlmostEqual(v,expected[k],places=8)
        with self.assertRaises(ValueError): metrics(y,np.full_like(y,np.nan))
    def test_calibration_cannot_read_current_labels(self):
        raw={o:seasonal(self.data.values,o) for o in [288,576,864]}
        changed=self.data.values.copy(); changed[864:]=1e20
        np.testing.assert_array_equal(calibration(self.data.values,raw,864),calibration(changed,raw,864))
    def test_small_batch_overfit(self):
        seed_all(42); cfg=Config(hidden=16,lookback=144)
        ds=Windows(self.data.values,self.data.clock,864,cfg)
        batch=next(iter(DataLoader(ds,batch_size=4)))
        model=ForecastNet(cfg); opt=torch.optim.AdamW(model.parameters(),lr=.01)
        before=float(objective(model(batch),batch,cfg,{}).detach())
        for _ in range(100):
            opt.zero_grad(); loss=objective(model(batch),batch,cfg,{}); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        after=float(objective(model(batch),batch,cfg,{}).detach())
        self.assertLess(after,before*.15,(before,after))
    def test_balanced_loss_and_all_architecture_shapes(self):
        for kind in ['basic','enhanced','linear']:
            cfg=Config(model=kind,lookback=144,hidden=8,loss='balanced')
            ds=Windows(self.data.values,self.data.clock,720,cfg)
            batch=next(iter(DataLoader(ds,batch_size=8))); model=ForecastNet(cfg)
            out=model(batch); self.assertEqual(out.shape,(8,289))
            loss=objective(out,batch,cfg,training_scales(ds)); loss.backward()
            self.assertTrue(torch.isfinite(loss))
    def test_checkpoint_reload_and_fixed_origin_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'run'; cfg=Config(hidden=8,lookback=144,batch_size=16)
            train(self.data,cfg,864,dest,'cpu',epochs=2,max_batches=2)
            a=checkpoint_prediction(self.data,dest/'best.pt',864,'cpu')
            b=checkpoint_prediction(self.data,dest/'best.pt',864,'cpu')
            np.testing.assert_array_equal(a,b); self.assertEqual(a.shape,(289,217))
            self.assertTrue(np.isfinite(a).all() and (a>=0).all())
            with self.assertRaises(ValueError): checkpoint_prediction(self.data,dest/'best.pt',720,'cpu')
    def test_fixed_epoch_training_does_not_score_audit_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=Config(model='enhanced',hidden=8,lookback=144,batch_size=4)
            d=Data(); d.values[AUDIT:]=np.nan
            result=train(d,cfg,AUDIT,Path(tmp)/'frozen','cpu',epochs=1,fixed_epochs=True,max_batches=1)
            self.assertIsNone(result['scores'])
    def test_budget_limit_and_exclusive_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'budget.json'
            with Budget(path,'verify'):
                with self.assertRaises(FileExistsError):
                    with Budget(path,'verify'): pass
            self.assertGreaterEqual(read_json(path)['charged_seconds']['verify'],0)
            write_json(path,{'charged_seconds':{'search':48*3600},'events':[]})
            with self.assertRaises(BudgetExceeded):
                with Budget(path,'search'): pass
            self.assertFalse(path.with_suffix('.lock').exists())
    def test_resume_matches_uninterrupted_cpu_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=Config(hidden=8,lookback=144,batch_size=8)
            a,b=Path(tmp)/'continuous',Path(tmp)/'resumed'
            train(self.data,cfg,864,a,'cpu',epochs=3,max_batches=1)
            train(self.data,cfg,864,b,'cpu',epochs=1,max_batches=1)
            train(self.data,cfg,864,b,'cpu',epochs=3,max_batches=1,resume=True)
            x=torch.load(a/'last.pt',weights_only=True)['state_dict']
            y=torch.load(b/'last.pt',weights_only=True)['state_dict']
            for k in x: torch.testing.assert_close(x[k],y[k],rtol=0,atol=0)
    def test_freeze_detects_evidence_change(self):
        from lstm_lab.experiment import freeze,verify_frozen
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'run'; ref=Path(tmp)/'ref'; cfg=Config().to_dict()
            candidate={'config':cfg,'mode':'single','replicas':[{'config':cfg,'folds':[{'best_epoch':3},{'best_epoch':5},{'best_epoch':7}]}]}
            write_json(out/'candidates.json',[candidate]); write_json(ref/'manifest.json',{'test_fixture':True})
            freeze(self.data,out,ref)
            frozen=verify_frozen(self.data,out,ref); self.assertEqual(frozen['members'][0]['epochs'],5)
            write_json(out/'candidates.json',[])
            with self.assertRaises(ValueError): verify_frozen(self.data,out,ref)

if __name__=='__main__': unittest.main()
