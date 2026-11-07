"""Replay GPU checkpoints and measure tiny/peak branch contributions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from experiment import HORIZON,sha,write
from r70_joint_guards_gpu import directions
from grid273_hazard_peak_gpu import Expert,infer,build_features
from grid273_context_peak_gpu import ContextExpert,context_features
from grid273_hierarchical_peak_gpu import infer as infer_hierarchy
import grid273_sunday_coverage_gpu as coverage
from evaluate_grid_hazard_peak import build_options,scored

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','reference','training','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--calibration',type=Path)
    p.add_argument('--r70-predictions',type=Path)
    p.add_argument('--protected',action='store_true')
    p.add_argument('--origins',nargs='+',type=int,default=[1439,1728])
    args=p.parse_args()
    assert torch.cuda.is_available() and 'RTX 5090' in torch.cuda.get_device_name()
    torch.set_num_threads(4)
    t=pd.read_csv(args.data/'grid_train.csv')
    m=pd.read_csv(args.data/'grid_cell_membership.csv').set_index('grid_id')
    parent,_=pd.factorize(m.loc[t.columns[1:],'cell_id'])
    truth=t.iloc[:,1:].to_numpy(float)
    frozen=json.loads((args.output/'frozen_selection.json').read_text())
    assert frozen['selected'] is not None
    w=np.array(frozen['selected']['weights']); names=frozen['options']; device=torch.device('cuda')
    result={}
    for o in args.origins:
        base=np.load(args.reference/f'prediction_{o}.npy',allow_pickle=False)
        if args.protected:
            from evaluate_grid_protected_peak import protected_options
            assert args.calibration is not None
            pool,audit=protected_options(args.training,o,base,args.calibration)
        elif args.calibration:
            from evaluate_grid_final_peak import augmented_options
            pool,audit=augmented_options(args.training,o,base,args.calibration)
        else:
            pool,audit=build_options(args.training,o,base)
        x,a=build_features(truth,parent,o)
        changed=np.vstack([truth[:o],np.full((HORIZON,273),1e12)])
        xx,aa=build_features(changed,parent,o)
        np.testing.assert_array_equal(x,xx); np.testing.assert_array_equal(a,aa)
        proofs=[]
        contextual=None
        for name,meta in audit.items():
            if meta.get('model')=='hierarchical_peak':
                assert args.r70_predictions is not None
                path=Path(meta['checkpoint_path'])
                anchor=np.load(args.r70_predictions/str(o)/'grand_pareto_5m.npy',allow_pickle=False)
                delta=infer_hierarchy(path,truth,parent,anchor,o)
                np.testing.assert_array_equal(delta,np.load(meta['prediction_path'],allow_pickle=False))
                np.testing.assert_array_equal(delta,infer_hierarchy(path,changed,parent,anchor,o))
                proofs.append(dict(name=name,model='hierarchical_peak',checkpoint_sha256=sha(path),
                    prediction_bitwise_equal=True,future_mutation_equal=True,parameter_delta_l2=meta['parameter_delta_l2']))
                continue
            path=args.training/str(o)/(name+'.pt')
            ck=torch.load(path,map_location='cpu',weights_only=True)
            assert ck['origin']==o and meta['max_label']==o-1
            is_context=any(k.startswith('history.') for k in ck['state_dict'])
            config_file=path.resolve().parents[1]/'coverage_config.json'
            if config_file.exists():
                coverage.ANCHOR=json.loads(config_file.read_text())['anchor']
                use_x,use_a=coverage.features(truth,parent,o)
                mut_x,mut_a=coverage.features(changed,parent,o)
                np.testing.assert_array_equal(use_x,mut_x);np.testing.assert_array_equal(use_a,mut_a)
                model=Expert(ck['width'],ck['parents'],ck['embedded']).to(device)
            elif is_context:
                if contextual is None:
                    cx,ca=context_features(truth,parent,o)
                    cxx,caa=context_features(changed,parent,o)
                    np.testing.assert_array_equal(cx,cxx); np.testing.assert_array_equal(ca,caa)
                    contextual=(cx,ca,cxx,caa)
                use_x,use_a,mut_x,mut_a=contextual
                model=ContextExpert(ck['width'],ck['parents'],ck['embedded']).to(device)
            else:
                use_x,use_a,mut_x,mut_a=x,a,xx,aa
                model=Expert(ck['width'],ck['parents'],ck['embedded']).to(device)
            model.load_state_dict(ck['state_dict'])
            center,scale=ck['center'].to(device),ck['scale'].to(device)
            pred,prob=infer(model,center,scale,use_x,use_a,parent,device)
            with np.load(args.training/str(o)/(name+'.npz'),allow_pickle=False) as z:
                np.testing.assert_array_equal(pred,z['predictions'])
                np.testing.assert_array_equal(prob,z['probabilities'])
            pp,qq=infer(model,center,scale,mut_x,mut_a,parent,device)
            np.testing.assert_array_equal(pred,pp); np.testing.assert_array_equal(prob,qq)
            proofs.append(dict(name=name,model='coverage_'+coverage.ANCHOR if config_file.exists() else ('context_cnn' if is_context else 'tabular'),checkpoint_sha256=sha(path),prediction_bitwise_equal=True,
                               future_mutation_equal=True,parameter_delta_l2=meta['parameter_delta_l2']))
            del model
            torch.cuda.empty_cache()
        matrix=directions(base,base,{n:pool[n] for n in names})
        pred=np.maximum(base+(frozen['damping']*matrix@w).reshape(base.shape),1.)
        np.testing.assert_array_equal(pred,np.load(args.output/f'prediction_{o}.npy',allow_pickle=False))
        row=dict(checkpoints=proofs,output_bitwise_equal=True,gpu=torch.cuda.get_device_name(),
                 source_sha256=sha(Path(__file__)))
        branches={
            'tiny':[i for i,n in enumerate(names) if n.endswith('_mape') or '_hazard_' in n],
            'peak':[i for i,n in enumerate(names) if n.endswith('_mae') or n.endswith('_rmse')],
            'masked':[i for i,n in enumerate(names) if n.endswith('_mask1') or n.endswith('_mask2')],
            'hierarchical':[i for i,n in enumerate(names) if '_calibration_' in n],
        }
        if o+HORIZON<=len(truth):
            y=truth[o:o+HORIZON]
            row['full_vs_reference']=scored(y,pred,base)
            row['reference_directory']=str(args.reference)
            if args.reference.name.startswith('v3_'):
                row['full_vs_v3']=row['full_vs_reference']
            row['ablation']={}
            for branch,indices in branches.items():
                removed=w.reshape(4,len(names)).copy(); removed[:,indices]=0.
                ablated=np.maximum(base+(frozen['damping']*matrix@removed.ravel()).reshape(base.shape),1.)
                row['ablation']['without_'+branch]=scored(y,ablated,base)
        else:
            csv=args.output/'grid273_TINY_PEAK_V4.csv'
            np.testing.assert_allclose(pd.read_csv(csv).iloc[:,1:],pred,rtol=1e-14,atol=1e-8)
            row['candidate_sha256']=sha(csv)
        result[str(o)]=row
    write(args.output/'gpu_verification.json',result)
    print(json.dumps(result,default=float),flush=True)

if __name__=='__main__':
    main()
