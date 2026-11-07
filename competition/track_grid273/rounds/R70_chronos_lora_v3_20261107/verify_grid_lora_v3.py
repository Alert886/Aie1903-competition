"""Replay saved adapters, relocate base paths, and ablate LoRA training."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from chronos import Chronos2Pipeline
from experiment import HORIZON, sha, write
from r70_gpu_study import evaluate
from r70_joint_guards_gpu import directions
from evaluate_grid_lora import action
from evaluate_grid_lora_v2 import bank,FAMILIES
from grid273_chronos_lora_v2 import MODEL_SHA, predict,free

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','reference','grouped','univariate','output','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--origins',nargs='+',type=int,default=[1439,1728])
    parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    assert sha(args.weights/'model.safetensors')==MODEL_SHA
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    frame=pd.read_csv(args.data/'grid_train.csv')
    values=frame.iloc[:,1:].to_numpy(float)
    dates=pd.date_range(pd.to_datetime(frame.iloc[0,0]),periods=len(values)+HORIZON,freq='5min')
    freeze=json.loads((args.output/'frozen_selection.json').read_text())
    assert freeze['selected'] is not None
    names=freeze['options']
    report={}
    for origin in args.origins:
        p=np.load(args.reference/f'prediction_{origin}.npy',allow_pickle=False)
        variants,audit=bank(args,origin,p)
        no_train={}
        seen={}
        proofs=[]
        for name in names:
            family,mode,method,step,kind=name.split('_')
            folder=getattr(args,family)/str(origin)/method
            meta=audit[family][method]
            groups=[np.array(c) for c in meta['groups']]
            key=(family,method)
            if key not in seen:
                frozen=np.load(folder/'frozen.npy',allow_pickle=False)
                if args.replay:
                    model=Chronos2Pipeline.from_pretrained(args.weights,local_files_only=True,device_map='cuda')
                    fresh=predict(model,values,dates,origin,method,groups)
                    np.testing.assert_array_equal(fresh,frozen)
                    del model
                    free()
                seen[key]=frozen
            adapter=folder/f'step_{step}'
            if not any(x['adapter']==str(adapter) for x in proofs):
                state=load_file(adapter/'adapter_model.safetensors')
                b_norm=sum(float(v.float().square().sum()) for k,v in state.items() if 'lora_B' in k)**.5
                assert b_norm>0. and np.isfinite(b_norm)
                proof=dict(adapter=str(adapter),trained_lora_b_norm=b_norm,sha256=sha(adapter/'adapter_model.safetensors'))
                if args.replay:
                    # Use a temporary adapter directory so the base model can be
                    # restored at a different filesystem location without edits.
                    with tempfile.TemporaryDirectory(prefix='grid273-lora-replay-') as temporary:
                        temp=Path(temporary)
                        config=json.loads((adapter/'adapter_config.json').read_text())
                        config['base_model_name_or_path']=str(args.weights.resolve())
                        (temp/'adapter_config.json').write_text(json.dumps(config),encoding='utf-8')
                        shutil.copyfile(adapter/'adapter_model.safetensors',temp/'adapter_model.safetensors')
                        model=Chronos2Pipeline.from_pretrained(temp,local_files_only=True,device_map='cuda')
                        fresh=predict(model,values,dates,origin,method,groups)
                        saved=np.load(folder/f'quantiles_{step}.npy',allow_pickle=False)
                        np.testing.assert_array_equal(fresh,saved)
                        changed=np.vstack([values[:origin],np.full((HORIZON,273),1e12)])
                        np.testing.assert_array_equal(fresh,predict(model,changed,dates,origin,method,groups))
                        proof.update(prediction_bitwise_equal=True,future_mutation_equal=True)
                        del model
                        free()
                proofs.append(proof)
            if mode=='innovation':
                no_train[name]=p
            else:
                limit=p*(.15+.70/(1.+(p/12000.)**2))
                limit=np.where(p>=1e6,.02*p,limit)
                no_train[name]=np.maximum(p+np.clip(action(seen[key],kind)-p,-limit,limit),1.)
        w=np.array(freeze['selected']['weights'])
        a=freeze['damping']
        fitted=np.maximum(p+(a*directions(p,p,{n:variants[n] for n in names})@w).reshape(p.shape),1.)
        ablated=np.maximum(p+(a*directions(p,p,no_train)@w).reshape(p.shape),1.)
        saved=args.output/f'prediction_{origin}.npy'
        if saved.exists():
            np.testing.assert_array_equal(fitted,np.load(saved,allow_pickle=False))
        item=dict(adapters=proofs,output_compared=saved.exists(),
                  output_bitwise_equal=True if saved.exists() else None,formal=origin==len(values),
                  mean_abs_change_without_training=float(abs(fitted-ablated).mean()))
        if origin+HORIZON<=len(values):
            y=values[origin:origin+HORIZON]
            item.update(trained_vs_v2=evaluate(y,fitted,p),frozen_vs_v2=evaluate(y,ablated,p),
                        trained_vs_frozen=evaluate(y,fitted,ablated))
        else:
            csv=pd.read_csv(args.output/'grid273_CHRONOS_LORA_V3.csv')
            np.testing.assert_allclose(csv.iloc[:,1:].to_numpy(float),fitted,rtol=1e-14,atol=1e-8)
            item['csv_sha256']=sha(args.output/'grid273_CHRONOS_LORA_V3.csv')
        report[str(origin)]=item
    write(args.output/('gpu_replay_verification.json' if args.replay else 'training_ablation.json'),report)
    print(json.dumps(report,default=float),flush=True)

if __name__=='__main__':
    main()
