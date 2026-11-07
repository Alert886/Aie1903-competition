"""Collect auditable training counts and the limits of the retrospective result."""
import argparse
import json
from pathlib import Path
from experiment import sha,write

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    root=args.root
    result=root/'grid_lora_joint_selection_20261107'
    selection=read(result/'frozen_selection.json')
    retrospective=read(result/'retrospective.json')
    export=read(result/'export.json')
    verify=read(result/'gpu_replay_verification.json')
    initial=read(root/'grid_lora_selection_20261107'/'frozen_selection.json')
    jobs=[]
    for family,name in [('grouped','grid_lora_dev_20261107'),('univariate','grid_lora_uni_dev_20261107')]:
        for origin in (861,1150,1439,1728):
            for method in ('raw','log'):
                folder=(root/name/str(origin)/method).resolve()
                meta=read(folder/'complete.json')
                trainable=read(folder/'trainable.json')
                plan=read(folder.parents[1]/'plan.json')
                assert meta['max_label']==origin-1 and meta['future_mutation_equal']
                assert 'RTX 5090' in meta['gpu']
                for filename,digest in meta['sha256'].items():
                    assert sha(folder/filename)==digest
                jobs.append(dict(family=family,origin=origin,method=method,steps=meta['steps'],
                     checkpoints=meta['checkpoints'],gpu=meta['gpu'],trainable_parameters=trainable['parameters'],
                     max_label=meta['max_label'],future_mutation_equal=True,peak_memory_bytes=meta['peak_memory_bytes'],
                     training_source_sha256=plan['source_sha256'],plan_sha256=sha(folder.parents[1]/'plan.json'),
                     base_weights_sha256=meta['weights_sha256'],checkpoint_hashes=meta['sha256']))
    assert len(jobs)==16 and sum(len(j['checkpoints']) for j in jobs)==32
    assert retrospective['eligible'] and all(v>0 for v in retrospective['score']['gains_pct'].values())
    assert all(v['output_bitwise_equal'] for v in verify.values())
    record=dict(track='Grid 273',reference='grid273_R70_GPU_BALANCED_V2.csv',
       candidate='grid273_CHRONOS_LORA_V3.csv',official_submission=False,
       official_score=None,rank_claim=None,gpu='NVIDIA GeForce RTX 5090',
       backbone='amazon/chronos-2',method='LoRA backbone adaptation plus bounded distributional forecast fusion',
       objective='equal mean of five relative metric changes against the same V2 reference',
       official_objective_unknown=True,
       development_origins=[861,1150],retrospective_origin=1439,formal_origin=1728,
       retrospective_previously_explored=True,validation_limit='All historical windows were previously explored. No new independent holdout or hidden competition targets are available.',
       data_sha256=sha(root/'input/data/grid_train.csv'),
       candidate_sha256=export['csv_sha256'],selection_sha256=sha(result/'frozen_selection.json'),
       successful_training_runs=len(jobs),saved_lora_checkpoints=sum(len(j['checkpoints']) for j in jobs),
       trained_parameters_per_run=jobs[0]['trainable_parameters'],
       development_selected=selection['selected'],retrospective=retrospective['score'],
       training_ablation_development=read(result/'training_ablation_development.json'),
       training_ablation_retrospective=read(result/'training_ablation_retrospective.json'),
       initial_attempt=dict(rejected=True,reason='Masked MAPE >=10000 increased 0.6366%, above the 0.5% cap.',
                            retrospective=read(root/'grid_lora_selection_20261107/retrospective.json')),
       screening_counts=dict(first_candidates=len(initial['dev']),second_single_directions=len(selection['single']),
                             second_constrained_profiles=len(selection['dev']),selected_directions=len(selection['options'])),
       criteria=dict(mean_gain_at_least_pct=.5,mae_rmse_increase_at_most_pct=.2,masked_increase_at_most_pct=.5),
       score_schema_note='Nested score.eligible is the earlier R70 study rule. The selected row and retrospective.eligible use this study criteria; numerical scores are unchanged.',
       training_jobs=jobs,gpu_replay=verify)
    write(result/'grid273_lora_v3_result_20261107.json',record)
    print(json.dumps(dict(candidate=record['candidate'],sha256=record['candidate_sha256'],runs=len(jobs),
         checkpoints=record['saved_lora_checkpoints'],retrospective=record['retrospective']),default=float),flush=True)

if __name__=='__main__':
    main()
