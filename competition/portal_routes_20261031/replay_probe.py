"""Check training-trajectory repeatability independently of checkpoint replay."""
import dataclasses
import numpy as np
import torch
import baseline
from common import *


def main():
    assert TRACK=='grid273'
    origin=576
    original=RUN/'scratch/mq_peer/s42/576/prediction500.npy'
    baseline.RUN=RUN/'training_replay_probe_20261101'
    cfg=next(c for c in baseline.configs() if c.name=='mq_peer')
    predictions=[]
    for name in ['repeat_a','repeat_b']:
        c=dataclasses.replace(cfg,name=name)
        baseline.train(c,origin)
        predictions.append(np.load(baseline.RUN/f'scratch/{name}/s42/{origin}/prediction500.npy'))
    def distance(a,b):
        return dict(exact=bool(np.array_equal(a,b)),max_difference=float(abs(a-b).max()),
                    mean_relative_difference=float(np.mean(abs(a-b)/np.maximum(b,1))))
    result=dict(same_process_same_seed=distance(*predictions),
         fresh_process_vs_recovery=distance(predictions[0],np.load(original)),
         deterministic_algorithms_enabled=torch.are_deterministic_algorithms_enabled(),
         cudnn_deterministic=torch.backends.cudnn.deterministic,
         flash_sdp_enabled=torch.backends.cuda.flash_sdp_enabled(),
         warning='This diagnoses repeatability; it does not reconstruct lost historical weights or measure an accuracy gain.')
    write(baseline.RUN/'result.json',result)
    print('REPLAY_PROBE',result,flush=True)


if __name__=='__main__':main()
