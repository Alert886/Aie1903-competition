"""Additional checks for the newly trained fusion calibrator."""
import numpy as np
import torch
from round07_risk_gate import features,measure,Calibrator
from round07_state_lstm import OUT
from common import *

d=Data();altered=Data();altered.values[720:]=1e12
for a,b in zip(features(d,720),features(altered,720)):np.testing.assert_array_equal(a,b)
y=d.values[720:1009];base=np.maximum(.9*y,1);candidate=np.maximum(.95*y,1)
t=lambda a:torch.tensor(a,dtype=torch.float32,device='cuda')
actual=measure(t(y),t(base),np.arange(len(y)))(t(candidate)).cpu().numpy()
expected=np.array([metrics(y,candidate)[k]/metrics(y,base)[k] for k in KEYS])
np.testing.assert_allclose(actual,expected,rtol=3e-6,atol=1e-6)
for kind in ['linear','mlp']:
    m=Calibrator(17,kind).cuda();xx=torch.zeros((*base.shape,17),device='cuda');delta=torch.ones((*base.shape,3),device='cuda')
    p=m(xx,t(base),delta);torch.testing.assert_close(p,t(base),rtol=0,atol=0)
    measure(t(y),t(base),np.arange(len(y)))(p).mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
write(OUT/'risk_checks.json',dict(prefix_invariant=True,official_metric_agreement=True,zero_initialized_identity=True,finite_gradients=True))
print('RISK_CHECKS_OK',TRACK)
