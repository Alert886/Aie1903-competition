"""Report coverage correction separately from the revised risk allowance."""
import argparse,json,shutil,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from experiment import NAMES,sha,write
from evaluate_grid_hazard_peak import scored

def read(p):return json.loads(p.read_text())

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();r=a.root
    out=r/'grid_coverage_selected_20261107';frame=pd.read_csv(r/'input/data/grid_train.csv');dates=pd.to_datetime(frame.iloc[:,0])
    truth=frame.iloc[1439:1728,1:].to_numpy(float);pred=np.load(out/'prediction_1439.npy',allow_pickle=False)
    verify=read(out/'gpu_verification.json');assert all(row['output_bitwise_equal'] for row in verify.values())
    candidate=out/'grid273_COVERAGE_V5.csv';shutil.copyfile(out/'grid273_COVERAGE_V5_OVERALL.csv',candidate)
    comparisons={}
    for name,path in [('V4',r/'v4_reference_windows_20261107/prediction_1439.npy'),
       ('V3',r/'v3_reference_windows_20261107/prediction_1439.npy'),('V2',r/'v2_reference_windows_20261107/prediction_1439.npy'),
       ('R70',r/'rebuilt/predictions/1439/grand_pareto_5m.npy')]:
        comparisons[name]=scored(truth,pred,np.load(path,allow_pickle=False))
    jobs=[];coverage=[]
    for anchor in ('median','mean'):
        root=r/f'grid_coverage_{anchor}_dev_20261107'
        for origin in (861,1150,1439,1728):
            real=(root/str(origin)).resolve();config=read(real.parent/'coverage_config.json')
            assert config['anchor']==anchor and config['first_label']==48
            for variant in ('shared','embedded'):
                for seed in (1903,2730):
                    checkpoints=[]
                    for step in (200,600):
                        stem=f'{variant}_{seed}_{step}';meta=read(real/(stem+'.json'))
                        assert meta['max_label']==origin-1 and meta['future_feature_mutation_equal']
                        assert sha(real/(stem+'.pt'))==meta['checkpoint_sha256']
                        assert sha(real/(stem+'.npz'))==meta['predictions_sha256']
                        checkpoints.append(meta)
                    jobs.append(dict(anchor=anchor,origin=origin,variant=variant,seed=seed,
                      config=config,config_sha256=sha(real.parent/'coverage_config.json'),checkpoints=checkpoints))
    assert len(jobs)==32 and sum(len(j['checkpoints']) for j in jobs)==64
    for origin in (861,1150,1439,1728):
        new=np.arange(48,origin);old=np.arange(336,origin)
        sunday=(dates.dt.dayofweek==6).to_numpy()
        coverage.append(dict(origin=origin,old_unique_time_rows=len(old),new_unique_time_rows=len(new),
           old_sunday_label_rows=int(sunday[old].sum()),new_sunday_label_rows=int(sunday[new].sum()),
           first_new_label_timestamp=str(dates.iloc[48]),last_label_timestamp=str(dates.iloc[origin-1])))
    assert all(row['new_sunday_label_rows']==242 and row['old_sunday_label_rows']==0 for row in coverage)
    old=read(r/'grid_coverage_old_control_filtered_20261107/retrospective.json')
    balanced=read(r/'grid_coverage_balanced_selection_20261107/retrospective.json')
    record=dict(track='Grid273',candidate=candidate.name,candidate_sha256=sha(candidate),
       reference='grid273_TINY_PEAK_V4.csv',official_submission=False,official_score=None,
       successful_training_runs=32,saved_checkpoints=64,gpu=torch.cuda.get_device_name(),
       torch=torch.__version__,cuda=torch.version.cuda,python=sys.version,
       method='Short-history availability features and Sunday supervision; mean/median anchors; constrained fusion.',
       training_coverage=coverage,training_jobs=jobs,retrospective_comparisons=comparisons,
       selected=read(out/'frozen_selection.json')['selected'],safety_filter=read(out/'safety_filter.json'),
       declared_modes=dict(balanced=read(r/'grid_coverage_balanced_selection_20261107/coverage_selection_config.json'),
                           overall=read(out/'coverage_selection_config.json')),
       conservative_comparison=balanced,
       old_experts_same_risk_budget=old,
       old_control_safety_filter=read(r/'grid_coverage_old_control_filtered_20261107/safety_filter.json'),
       old_control_development=read(r/'grid_coverage_old_control_selection_20261107/frozen_selection.json')['selected'],
       new_initial_development=read(r/'grid_coverage_overall_selection_20261107/frozen_selection.json')['selected'],
       control_limit='Risk budget is matched, but supervision coverage, input availability features and anchors change together; this is not an isolated causal estimate of Sunday labels.',
       validation_used_for_selection=True,validation_previously_explored=True,
       validation_limit='1439 was used to reject profiles exceeding the declared caps and was also explored in previous research. No independent test set; no held-out Saturday truth.',
       actual_official_regression_cap_unknown=True,
       objective='Equal mean of five relative metric changes against the same reference. Cross-round R70-normalized results are also reported.',
       gpu_replay=verify,source_sha256=sha(Path(__file__)),training_data_sha256=sha(r/'input/data/grid_train.csv'))
    write(out/'grid273_coverage_v5_result_20261107.json',record)
    print(json.dumps(dict(sha256=record['candidate_sha256'],comparisons=comparisons,
       old_control_mean_gain=old['score']['mean_gain_pct'],balanced=balanced['score']),default=float),flush=True)
if __name__=='__main__':main()
