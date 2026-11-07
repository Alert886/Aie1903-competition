"""Reproduce R8, train only missing aligned prefixes, and audit lower bounds."""
import os
os.environ['TRACK']='grid273'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True);p.add_argument('--canonical-data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.source.resolve()))
    import common
    import scratch_core as core
    import round08_mape as r8
    assert torch.cuda.is_available() and 'RTX 5090' in torch.cuda.get_device_name()
    data=common.Data();canonical=pd.read_csv(a.canonical_data/'grid_train.csv')
    np.testing.assert_array_equal(data.values,canonical.iloc[:,1:].to_numpy(float))
    a.output.mkdir(parents=True)
    schedule={861:250,1150:1500,1439:1500,1728:1500};seeds=(42,1903,2026)
    write(a.output/'plan.json',dict(schedule=schedule,seeds=seeds,training_origins=[861,1150],
       existing_checkpoint_origins=[1439,1728],gpu=torch.cuda.get_device_name(),
       runner_source_sha256=sha(Path(__file__)),original_r8_source_sha256=sha(a.source/'round08_mape.py'),
       data_equal=True,canonical_sha256=sha(a.canonical_data/'grid_train.csv'),archived_data_fingerprint=data.fingerprint))
    for seed in seeds:
        for origin in (861,1150):
            folder=r8.OUT/'lstm/mape_direct'/f's{seed}'/str(origin)
            assert not folder.exists(),f'Keep missing-prefix training separate: {folder}'
            r8.train('mape_direct',origin,seed,schedule[origin])
    audits={}
    for origin,step in schedule.items():
        core.runtime(42);torch.use_deterministic_algorithms(True)
        members=[];proof=[]
        for seed in seeds:
            folder=r8.OUT/'lstm/mape_direct'/f's{seed}'/str(origin)
            checkpoint=folder/f'step{step}.pt';ck=torch.load(checkpoint,weights_only=True)
            assert ck['origin']==origin and ck['step']==step
            cfg=core.Config(**ck['config']);model=r8.MAPEModel(cfg).cuda();model.load_state_dict(ck['state_dict'])
            bank=core.Bank(data,origin,cfg,'cuda',training=False)
            pred=r8.infer(model,bank)
            np.testing.assert_array_equal(pred,np.load(folder/f'prediction{step}.npy',allow_pickle=False))
            changed=common.Data();changed.values[origin:]=1e12
            altered=core.Bank(changed,origin,cfg,'cuda',training=False)
            np.testing.assert_array_equal(pred,r8.infer(model,altered))
            members.append(pred)
            proof.append(dict(seed=seed,origin=origin,max_training_label=origin-1,step=step,
                checkpoint_path=str(checkpoint),checkpoint_sha256=sha(checkpoint),
                prediction_bitwise_equal=True,future_mutation_equal=True))
            del model,bank,altered;torch.cuda.empty_cache()
        members=np.stack(members);geo=np.exp(np.log(members.clip(1e-12)).mean(0))
        np.save(a.output/f'prediction_{origin}.npy',geo);np.save(a.output/f'members_{origin}.npy',members)
        audits[str(origin)]=dict(origin=origin,seeds=proof,prediction_sha256=sha(a.output/f'prediction_{origin}.npy'),
                               members_sha256=sha(a.output/f'members_{origin}.npy'))
    formal=np.load(a.output/'prediction_1728.npy',allow_pickle=False)
    common.csv(data,formal,a.output/'R8_RESTORED.csv')
    assert sha(a.output/'R8_RESTORED.csv')=='5b129807f626d8232dc3693a16c0c05ba464923a83f110eae68c948b95410683'
    floors=[]
    for origin in r8.ORIGINS:
        step=250 if origin<1008 else 1500
        m=np.stack([np.load(r8.OUT/'lstm/mape_direct'/f's{s}'/str(origin)/f'prediction{step}.npy') for s in seeds])
        pred=np.exp(np.log(m).mean(0));y=data.values[origin:origin+289]
        base=common.metrics(y,pred)
        floors.append(dict(origin=origin,raw=base,floor1=common.metrics(y,np.maximum(pred,1.))))
    positive=data.values[data.values>0]
    write(a.output/'audit.json',dict(origins=audits,official_r8_csv_sha256=sha(a.output/'R8_RESTORED.csv'),
         newly_trained_runs=6,new_checkpoints=12,gpu=torch.cuda.get_device_name(),
         public_minimum_positive=float(positive.min()),floor1_historical= floors,
         floor1_mape_nonincrease_condition='True positive targets must all be >=1. This condition is observed in public training data but hidden targets are not available.'))
    common.csv(data,np.maximum(formal,1.),a.output/'grid273_R8_FLOOR1_MAPE_RESEARCH.csv')
    print(json.dumps(dict(new_runs=6,formal_sha256=sha(a.output/'R8_RESTORED.csv'),
       raw_mape_mean=np.mean([x['raw']['MAPE'] for x in floors]),floor1_mape_mean=np.mean([x['floor1']['MAPE'] for x in floors]))),flush=True)

if __name__=='__main__':main()
