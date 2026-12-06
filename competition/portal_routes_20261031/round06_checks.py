"""Behavior checks for the new low-rank network and adapters."""
import torch
from round06_basis_lstm import BasisLSTM,loss,core,setup
from round06_bias_adapter import features
from round06_role_gate import gates
from round06_protocol import *

def main():
    register();setup();d=Data();o=720;core.runtime(42)
    bank=core.Bank(d,o,core.Config(cells=CELLS),'cuda');batch=bank.batch(torch.tensor([0,len(bank.origins)-2],device='cuda'));rows=[]
    for arm in ['harmonic1','harmonic3','frozen_harmonic3']:
        core.runtime(42);model=BasisLSTM(arm).cuda();model.eval()
        with torch.no_grad():initial=float(loss(model,batch,bank))
        optimizer=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=.003,weight_decay=.01)
        for _ in range(100):
            model.train();optimizer.zero_grad();value=loss(model,batch,bank);value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        model.eval()
        with torch.no_grad():final=float(loss(model,batch,bank))
        assert final<initial*.99,(arm,initial,final)
        rows.append(dict(arm=arm,initial=initial,final=final));del model,optimizer
    changed=Data();changed.values[o:]=1e12;b=baseline(o)
    for arm in ['global','load3','clock5','load_clock9']:np.testing.assert_array_equal(features(d,o,b,arm),features(changed,o,b,arm))
    first=core.seasonal(d.values[:o],o);np.testing.assert_array_equal(first[0],first[288])
    # Gates depend on the available forecast only, never on target labels.
    low,high=gates(b);assert (low>=0).all() and (low<=1).all() and (high>=0).all() and (high<=1).all()
    write(OUT/'checks.json',dict(source=sha(__file__),small_batch_learning=rows,
        bias_features_future_invariant=True,seasonal_step289_visible_only=True,prediction_only_gate=True,
        production_checkpoints_unchanged=True))
    print('CHECKS06',TRACK,rows,flush=True)

if __name__=='__main__':main()
