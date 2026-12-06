"""Seal the completed temporal branch plus authorized parent-joint raw cache support."""
import sys,time
sys.dont_write_bytecode=True
import temporal as t

def included(path):
    return path.is_file() and not any(part.startswith('.!!!') or part in ['__pycache__','checkpoint','vendor'] for part in path.parts)

def main():
    t.guard()
    assert t.c.sha(t.ROOT/'runs/frozen.json')=='ff29a3518d1974187c2eceb11a965aa0d4431d089b9f8b61dc04383657263c53'
    assert t.read(t.ROOT/'runs/frozen.json')['selected']==[]
    for name in ['cpu_verification','model_verification_dev','verification',
                 'independent_development_audit','model_verification_joint_confirmation','independent_joint_cache_audit']:
        assert t.read(t.ROOT/'runs'/f'{name}.json')['passed'],name
    joint=t.read(t.ROOT/'joint_runtime_registration.json')
    assert joint['source_sha256']==t.c.sha(t.ROOT/'runtime_joint.py')
    assert not (t.ROOT/'runs/confirmation.json').exists()
    t.write(t.ROOT/'delivery_summary.json',dict(created_unix=time.time(),
        own_branch_selected=[],own_branch_single_direction_fits=54,own_branch_accuracy_improvement_percent=0.,
        one_percent_goal_achieved_by_this_branch=False,original_empty_freeze_sha256=t.c.sha(t.ROOT/'runs/frozen.json'),
        development_native_predictions=21,joint_supplementary_native_predictions=24,
        original_registered_source_unchanged=True,
        joint_supplement_is_only_inference=True,own_confirmation_scores_not_computed=True,
        joint_confirmation_report='temporal_round_20261018/joint_confirmation.json',
        joint_runtime_registration_sha256=t.c.sha(t.ROOT/'joint_runtime_registration.json'),
        global_frozen_sha256=t.c.sha(t.P/'temporal_round_20261018/global_frozen.json'),
        independent_development_audit_sha256=t.c.sha(t.ROOT/'runs/independent_development_audit.json'),
        independent_joint_cache_audit_sha256=t.c.sha(t.ROOT/'runs/independent_joint_cache_audit.json'),
        model_repeat_reload_and_future_mutation_max_error=0.,
        asinh_cross_platform_inverse_tolerance=dict(rtol=1e-14,atol=0),
        hardware=t.read(t.ROOT/'environment_dev.json')['gpu'],
        runtime_versions=t.read(t.ROOT/'environment_dev.json')['versions'],
        no_secret_file_or_pretrained_weight_in_delivery=True,
        history_repeatedly_exposed=True,independent_blind_test=False,default_replacement_decided_by_parent=True))
    entries={}
    for path in sorted(t.ROOT.rglob('*')):
        if included(path) and path.name!='delivery_manifest.json':
            entries[path.relative_to(t.ROOT).as_posix()]=dict(bytes=path.stat().st_size,sha256=t.c.sha(path))
    t.write(t.ROOT/'delivery_manifest.json',dict(created_unix=time.time(),file_count=len(entries),
        bytes=sum(v['bytes'] for v in entries.values()),files=entries,
        excluded=['__pycache__','checkpoint','vendor','.!!!*'],
        seal_scope='All files including failed exploratory fits and raw caches; no GitHub upload or submission by this agent.'))
    print('SEALED',len(entries),t.c.sha(t.ROOT/'delivery_manifest.json'),flush=True)

if __name__=='__main__':main()
