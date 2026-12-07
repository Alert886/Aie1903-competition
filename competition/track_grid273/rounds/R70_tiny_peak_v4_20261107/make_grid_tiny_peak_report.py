"""Collect complete V4 training, failed approaches, and comparative metrics."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sys
from experiment import HORIZON,NAMES,sha,write
from evaluate_grid_hazard_peak import scored

def read(p):return json.loads(p.read_text())

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args();r=args.root
    out=r/'grid_combined_peak_selection_20261107'; y=pd.read_csv(r/'input/data/grid_train.csv').iloc[1439:1728,1:].to_numpy(float)
    v4=np.load(out/'prediction_1439.npy',allow_pickle=False)
    comparisons={}
    for name,path in [('V3',r/'v3_reference_windows_20261107/prediction_1439.npy'),
                      ('V2',r/'v2_reference_windows_20261107/prediction_1439.npy'),
                      ('R70',r/'rebuilt/predictions/1439/grand_pareto_5m.npy')]:
        comparisons[name]=scored(y,v4,np.load(path,allow_pickle=False))
    jobs=[]
    for family,folder in [('tabular','grid_hazard_peak_dev_20261107'),('context_cnn','grid_context_peak_dev_20261107')]:
        for origin in (861,1150,1439,1728):
            for variant in ('shared','embedded'):
                for seed in (1903,2730):
                    items=[]
                    for step in (200,600):
                        stem=f'{variant}_{seed}_{step}'
                        f=r/folder/str(origin)
                        meta=read(f/(stem+'.json'))
                        assert meta['max_label']==origin-1 and meta['future_feature_mutation_equal']
                        assert sha(f/(stem+'.pt'))==meta['checkpoint_sha256']
                        assert sha(f/(stem+'.npz'))==meta['predictions_sha256']
                        items.append(meta)
                    jobs.append(dict(family=family,origin=origin,variant=variant,seed=seed,checkpoints=items))
    for origin in (861,1150,1439,1728):
        for ridge in (.003,.03):
            items=[]
            for step in (200,600):
                f=r/'grid_hierarchical_peak_20261107'/str(origin);stem=f'ridge{ridge}_{step}'
                meta=read(f/(stem+'.json'))
                assert meta['max_label']<origin and meta['future_feature_mutation_equal']
                assert sha(f/(stem+'.pt'))==meta['checkpoint_sha256']
                assert sha(f/(stem+'.npy'))==meta['prediction_sha256']
                items.append(meta)
            jobs.append(dict(family='hierarchical_peak',origin=origin,ridge=ridge,checkpoints=items))
    assert len(jobs)==40 and sum(len(j['checkpoints']) for j in jobs)==80
    trials={}
    for name,folder in [('tabular','grid_hazard_peak_selection_20261107'),('context','grid_context_peak_selection_20261107'),
                        ('combined','grid_combined_peak_selection_20261107'),('plus_hierarchy','grid_final_peak_selection_20261107'),
                        ('protected_peak','grid_protected_peak_selection_20261107')]:
        selection=read(r/folder/'frozen_selection.json')
        retrospective=r/folder/'retrospective.json'
        trials[name]=dict(selection=selection['selected'],screened_directions=len(selection['single']),
                         profiles=selection['profiles'],retrospective=read(retrospective) if retrospective.exists() else None,
                         frozen_selection_sha256=sha(r/folder/'frozen_selection.json'))
    verify=read(out/'gpu_verification.json')
    assert all(v['output_bitwise_equal'] and all(c['prediction_bitwise_equal'] and c['future_mutation_equal'] for c in v['checkpoints']) for v in verify.values())
    v3=np.load(r/'v3_reference_windows_20261107/prediction_1439.npy',allow_pickle=False)
    micro=(y>0)&(y<=10);e3=np.divide(abs(v3-y),y,out=np.zeros_like(y),where=y>0);e4=np.divide(abs(v4-y),y,out=np.zeros_like(y),where=y>0)
    record=dict(track='Grid273',candidate='grid273_TINY_PEAK_V4.csv',reference='grid273_CHRONOS_LORA_V3.csv',
      official_submission=False,official_score=None,rank_claim=None,
      objective='Equal mean of five relative metric changes against the same reference; not an official combined score.',
      successful_training_runs=40,saved_checkpoints=80,epochs_per_run_note='600 optimizer steps; overlapping-label weights and sampling importance corrections apply.',
      training_families=dict(tabular=16,past_24h_context_cnn=16,hierarchical_peak_calibration=8),
      gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=torch.__version__,python=sys.version,
      development=[861,1150],retrospective=1439,formal=1728,retrospective_previously_explored=True,
      validation_limit='Historical windows have been used repeatedly for model development. No independent new holdout or official hidden targets are available.',
      candidate_sha256=sha(out/'grid273_TINY_PEAK_V4.csv'),training_data_sha256=sha(r/'input/data/grid_train.csv'),
      retrospective_comparisons=comparisons,training_jobs=jobs,trials=trials,gpu_replay=verify,
      contribution_note='The selected candidate uses the tabular and context CNN expert blend. Hierarchical peak calibration was screened but not selected; hard peak protection failed the minimum average gain.',
      target_defined_diagnostics_only=dict(tiny_point_count=int(micro.sum()),all_point_count=int(y.size),
          tiny_mape_sum_v3=float(e3[micro].sum()),tiny_mape_sum_v4=float(e4[micro].sum())),
      criteria=dict(min_mean_gain_pct=.5,max_mae_rmse_increase_pct=.2,max_masked_increase_pct=.4),
      cpu_operations='Feature generation and SLSQP constrained fusion weights; neural expert training and saved-weight replay ran on the provided RTX5090.')
    write(out/'grid273_tiny_peak_v4_result_20261107.json',record)
    print(json.dumps(dict(candidate_sha256=record['candidate_sha256'],runs=40,checkpoints=80,comparisons=comparisons),default=float),flush=True)

if __name__=='__main__':main()
