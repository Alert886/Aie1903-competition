"""Control unequal R8 update budgets without replacing formal model weights."""
import os
os.environ['TRACK']='grid273'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,shutil,sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--gridroot',type=Path,required=True);a=ap.parse_args()
    source=a.gridroot/'r8_source_20261107/portal_routes_20261031';sys.path.insert(0,str(source))
    import common
    import scratch_core as core
    import round08_mape as r8
    out=a.root/'r8_budget_aligned';out.mkdir(exist_ok=True);r8.OUT=out/'training'
    data=common.Data();canonical=pd.read_csv(a.gridroot/'input/data/grid_train.csv').iloc[:,1:].to_numpy(float)
    np.testing.assert_array_equal(data.values,canonical)
    assert torch.cuda.is_available() and '5090' in torch.cuda.get_device_name()
    plan=dict(source_sha256=sha(Path(__file__)),original_training_source_sha256=sha(source/'round08_mape.py'),
              original_schedule={'861':250,'1150':1500,'1439':1500,'1728':1500},controlled_schedule={str(o):1500 for o in (861,1150,1439,1728)},
              new_training_origins=[861],reused_origins=[1150,1439,1728],seeds=[42,1903,2026],formal_weights_changed=False,
              data_sha256=sha(a.gridroot/'input/data/grid_train.csv'),gpu=torch.cuda.get_device_name(),independent_validation=False,official_result=None)
    write(out/'PLAN.json',plan)
    for seed in plan['seeds']:r8.train('mape_direct',861,seed,1500)
    audits={}
    for origin in (861,1150,1439,1728):
        if origin!=861:
            for name in (f'members_{origin}.npy',f'prediction_{origin}.npy'):
                shutil.copyfile(a.gridroot/'r8_aligned_20261107'/name,out/name)
            audits[str(origin)]=dict(reused=True,members_sha256=sha(out/f'members_{origin}.npy'))
            continue
        members=[];proof=[]
        for seed in plan['seeds']:
            path=r8.OUT/f'lstm/mape_direct/s{seed}/861/step1500.pt';ck=torch.load(path,weights_only=True)
            assert ck['origin']==861 and ck['step']==1500
            core.runtime(seed);torch.use_deterministic_algorithms(True)
            cfg=core.Config(**ck['config']);model=r8.MAPEModel(cfg).cuda();model.load_state_dict(ck['state_dict'])
            bank=core.Bank(data,861,cfg,'cuda',training=False);p=r8.infer(model,bank)
            np.testing.assert_array_equal(p,np.load(path.parent/'prediction1500.npy'))
            changed=common.Data();changed.values[861:]=1e12;altered=core.Bank(changed,861,cfg,'cuda',training=False)
            np.testing.assert_array_equal(p,r8.infer(model,altered));members.append(p)
            proof.append(dict(seed=seed,origin=861,step=1500,max_training_label=860,checkpoint_sha256=sha(path),reload_bitwise_equal=True,future_mutation_equal=True))
            del bank,model,altered;torch.cuda.empty_cache()
        members=np.stack(members);geo=np.exp(np.log(np.maximum(members,1e-12)).mean(0));np.save(out/'members_861.npy',members);np.save(out/'prediction_861.npy',geo)
        old=np.load(a.gridroot/'r8_aligned_20261107/prediction_861.npy');y=canonical[861:1150]
        audits['861']=dict(reused=False,proof=proof,members_sha256=sha(out/'members_861.npy'),old_250_metrics=common.metrics(y,old),new_1500_metrics=common.metrics(y,geo))
    shutil.copyfile(a.gridroot/'r8_aligned_20261107/R8_RESTORED.csv',out/'R8_RESTORED.csv')
    assert sha(out/'R8_RESTORED.csv')=='5b129807f626d8232dc3693a16c0c05ba464923a83f110eae68c948b95410683'
    write(out/'AUDIT.json',dict(new_gpu_runs=3,new_checkpoints=9,formal_weights_changed=False,origins=audits))
    print('R8_BUDGET_CONTROL_COMPLETE',json.dumps(audits['861']),flush=True)
if __name__=='__main__':main()
