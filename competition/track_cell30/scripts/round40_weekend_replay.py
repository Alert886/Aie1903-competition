"""For a Sunday-only learner, freeze its unidentifiable weekend flag to training value.

Weights stay unchanged. Preserve original predictions as an explicit diagnostic.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from train import Bank,Model,infer,write


def main(args):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    table=pd.read_csv(args.data);values=table.iloc[:,1:].to_numpy(dtype=float)
    dates=pd.date_range(pd.to_datetime(table.iloc[0,0]),periods=2017,freq='5min');records=[]
    for path in sorted(args.runs.glob('weekend_only/s*/*/model.pt')):
        ck=torch.load(path,weights_only=True);o=ck['origin'];assert ck['weekday_weight']==0
        bank=Bank(values,dates,o,0.,'cuda')
        assert np.all(dates[bank.target_ids].dayofweek>=5)
        model=Model().cuda();model.load_state_dict(ck['state_dict'])
        np.testing.assert_array_equal(infer(model,bank),np.load(path.parent/'prediction.npy'))
        bank.clock[:,2]=1.
        p=infer(model,bank);np.save(path.parent/'prediction_constant_weekend.npy',p)
        changed=values.copy();changed[o:]=1e12;other=Bank(changed,dates,o,0.,'cuda');other.clock[:,2]=1.
        np.testing.assert_array_equal(infer(model,other),p)
        records.append(dict(origin=o,seed=ck['seed'],all_training_targets_weekend=True,
            future_mutation_equal=True,weights_unchanged=True,constant_calendar_value=1))
        del model,bank,other;torch.cuda.empty_cache()
    assert len(records)==8
    write(args.runs/'weekend_constant_flag_replay.json',dict(records=records,
        rationale='weekend-only labels contain no examples of calendar value 0; freeze unidentifiable feature to observed value',
        previous_predictions_preserved=True))
    print('WEEKEND_FLAG_REPLAY',len(records))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--runs',type=Path,required=True)
    main(p.parse_args())
