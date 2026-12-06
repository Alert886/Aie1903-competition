"""Independent reload, finite-gradient learning and seasonal-boundary checks."""
import argparse,importlib.util
from pathlib import Path
import numpy as np
import torch
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('--module',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();spec=importlib.util.spec_from_file_location('training',args.module);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    values=pd.read_csv(args.data).iloc[:,1:].to_numpy(dtype=float);checked=0;learning=[]
    for o in m.ORIGINS:
        bank=m.Bank(values,o,'cuda')
        expected=values[np.arange(o-288,-1,-288)].mean(0)
        np.testing.assert_allclose(m.prior(values[:o],o)[288],expected,rtol=1e-14)
        for name in m.SPECS:
            for seed in m.SEEDS:
                for step in m.STEPS:
                    folder=args.out/name/f's{seed}'/str(o)
                    ck=torch.load(folder/f'step{step}.pt',weights_only=True)
                    model=m.Model(name=='coarse_detail').cuda();model.load_state_dict(ck['state_dict'])
                    np.testing.assert_array_equal(m.infer(model,bank),np.load(folder/f'prediction{step}.npy'))
                    checked+=1;del model
        del bank
    for detail in [False,True]:
        torch.manual_seed(42);bank=m.Bank(values,1008,'cuda');model=m.Model(detail).cuda();opt=torch.optim.Adam(model.parameters(),lr=1e-3)
        def loss():
            pred=model(bank.batch([0]));truth=bank.y[[0]].reshape(-1,m.H);err=pred-truth
            return .5*(err.abs().mean()/bank.loss_scale[0]+err.square().mean().sqrt()/bank.loss_scale[1])
        model.train();before=float(loss().detach())
        for _ in range(50):
            opt.zero_grad();value=loss();value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
        after=float(loss().detach());assert after<before
        learning.append(dict(detail=detail,before=before,after=after));del model,bank,opt
    m.write(args.out.parent/'gpu_verification.json',dict(checkpoint_predictions_reloaded=checked,
        learning_checks=learning,seasonal_289th_checked_origins=m.ORIGINS,
        scope='New raw-data LSTM only; does not audit lost or inherited foundation weights'))
    print('VERIFIED',checked,learning,flush=True)

if __name__=='__main__':main()
