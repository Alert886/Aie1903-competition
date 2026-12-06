"""Focused checks for new window-risk loss and uncertainty decisions."""
import torch
from common import *
import robust_lstm_round as robust
from quantile_risk_round import correction
from distribution_decision_round import prefix_scales

def main():
    robust.setup();robust.core.runtime(42);d=Data()
    cfg=next(c for c in robust.pure.configurations() if c.name==('refine_smooth_1.0' if TRACK=='cell30' else 'sqrt_balanced'))
    bank,model=robust.pure.make(cfg,d,720)
    # A late training origin has many unavailable labels; these must have zero influence.
    b=bank.batch(torch.tensor([0,len(bank.origins)-2],device='cuda'))
    model.eval();before=robust.loss(model,b,cfg,bank,'window_risk')
    changed={k:v.clone() if torch.is_tensor(v) else v for k,v in b.items()}
    changed['y'].masked_fill_(~b['mask'].expand_as(changed['y']),1e10)
    changed['target'].masked_fill_(~b['mask'].expand_as(changed['target']),1000)
    after=robust.loss(model,changed,cfg,bank,'window_risk')
    torch.testing.assert_close(before,after,rtol=0,atol=0)
    model.train();model.zero_grad();value=robust.loss(model,b,cfg,bank,'window_risk');value.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    changed_data=Data();changed_data.values[720:]=1e12
    changed_bank,_=robust.pure.make(cfg,changed_data,720)
    np.testing.assert_array_equal(robust.pure.prediction(model,bank,cfg),robust.pure.prediction(model,changed_bank,cfg))
    assert prefix_scales(d.values[:720])==prefix_scales(changed_data.values[:720])
    base=np.full((289,CELLS),THRESHOLDS[0]);q=np.arange(1,10)[:,None,None]*base[None]/5
    raw=correction(base,q,'load_quantile');shrunk=correction(base,q,'uncertainty_shrink')
    assert (np.abs(shrunk)<=np.abs(raw)+1e-10).all()
    assert (np.abs(shrunk)<=.025*base+1e-10).all()
    result=dict(masked_labels_invariant=True,prefix_invariant=True,gradients_finite=True,
        uncertainty_only_reduces_correction=True,source=sha(__file__))
    write(RUN/'robust_lstm_20261101/checks.json',result);print(TRACK,'FEEDBACK_CHECKS_PASSED',result)

if __name__=='__main__':main()
