"""Verify saved weekend LSTMs and compare fixed-sample training loss to initialization."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train import Bank,Model,infer,write


def main(args):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    table=pd.read_csv(args.data);values=table.iloc[:,1:].to_numpy(dtype=float)
    dates=pd.date_range(pd.to_datetime(table.iloc[0,0]),periods=2017,freq='5min')
    records=[]
    for path in sorted(args.runs.glob('*/s*/*/model.pt')):
        ck=torch.load(path,weights_only=True);o=ck['origin'];seed=ck['seed'];weight=ck['weekday_weight']
        bank=Bank(values,dates,o,weight,'cuda')
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);initial=Model().cuda()
        fitted=Model().cuda();fitted.load_state_dict(ck['state_dict'])
        p=infer(fitted,bank);np.testing.assert_array_equal(p,np.load(path.parent/'prediction.npy'))
        rng=np.random.default_rng(735);losses=[]
        with torch.inference_mode():
            for _ in range(8):
                batch,y=bank.batch(rng);scores=[]
                for model in [initial,fitted]:
                    e=(model(batch)-y)/bank.global_scale
                    scores.append(float(.5*(e.abs().mean()+torch.sqrt(e.square().mean()+1e-8))))
                losses.append(scores)
        loss=np.mean(losses,axis=0)
        records.append(dict(path=str(path),origin=o,seed=seed,weekday_weight=weight,
            prediction_reload_equal=True,initial_training_loss=float(loss[0]),trained_training_loss=float(loss[1]),
            lower_training_loss=bool(loss[1]<loss[0])))
        del bank,initial,fitted;torch.cuda.empty_cache()
    assert len(records)==26
    result=dict(records=records,checkpoints_verified=26,models_with_lower_training_loss=sum(r['lower_training_loss'] for r in records))
    write(args.runs/'verification.json',result);print('VERIFIED',result['checkpoints_verified'],'LOWER_TRAIN_LOSS',result['models_with_lower_training_loss'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--runs',type=Path,required=True)
    main(p.parse_args())
