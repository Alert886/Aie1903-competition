"""Bind all finite development decisions before any new confirmation evaluation."""
from pathlib import Path
import time
import joint as j
R=j.R;P=j.P

def main():
    j.guard()
    names={
        'distribution':'distribution_shape_20261018/frozen.json',
        'temporal':'foundation_temporal_20261018/runs/frozen.json',
        'pure':'lstm_lowrank_20261018/runs/frozen.json',
        'joint':'temporal_round_20261018/joint_frozen.json'}
    branch={name:j.read(P/path) for name,path in names.items()}
    assert branch['distribution']['CONF_read'] is False
    assert branch['temporal']['CONF_not_read'] is True
    assert branch['pure']['development_only'] is True
    assert branch['joint']['CONF_read'] is False
    assert j.read(R/'joint_development_audit.json')['passed']
    assert j.read(P/'distribution_shape_20261018/audit_result.json')['passed']
    sources=[R/'confirm_joint.py',R/'audit_final.py',P/'foundation_temporal_20261018/runtime_joint.py']
    paths=[P/path for path in names.values()]+sources+[
        R/'joint_protocol.json',R/'joint_development.json',R/'joint_input_binding.json',R/'joint_development_audit.json',
        P/'distribution_shape_20261018/protocol.json',P/'distribution_shape_20261018/development.json',
        P/'foundation_temporal_20261018/protocol.json',P/'foundation_temporal_20261018/source_registration.json',
        P/'foundation_temporal_20261018/joint_runtime_registration.json',
        P/'foundation_temporal_20261018/runs/development.json',
        P/'lstm_lowrank_20261018/protocol.json',P/'lstm_lowrank_20261018/runs/registration.json',
        P/'lstm_lowrank_20261018/runs/all_dev_results.json',Path(__file__)]
    j.write(R/'global_frozen.json',dict(created_unix=time.time(),confirmation_authorized=True,
        joint_frozen_sha256=j.sha(R/'joint_frozen.json'),
        confirmation_sources={p.relative_to(P).as_posix():j.sha(p) for p in sources},
        files={p.relative_to(P).as_posix():j.sha(p) for p in paths},
        selected=dict(distribution=[r['name'] for r in branch['distribution']['selected']],
            temporal=[r['name'] for r in branch['temporal']['selected']],
            pure=[r['id'] for r in branch['pure']['candidates']],
            joint=[r['name'] for r in branch['joint']['selected']]),
        frozen_before_any_new_confirmation=True,confirmation_is_historically_exposed=True,
        rules='No further fitting, candidate additions or coefficient edits. Reconstruct fixed recipes at576,1152,1439,1728;evaluate six historical windows,require>=4meanwins,meanlower,majoritywindowsbetter,boundedregression against stable and fixedtarget. Five preferred. All trials retained even if no upgrade. No official submission.'))
    print('GLOBAL_FROZEN',j.sha(R/'global_frozen.json'))

if __name__=='__main__':main()
