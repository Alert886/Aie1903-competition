"""Cross-check root audit, unique timestamps, and fixed pure-only seed substitution."""
import time
import numpy as np
import audit_root_joint as a

def main():
    a.main('final')
    f=a.read(a.TARGET/'runs/joint_frozen.json');data=a.Data();protocol=a.read(a.TARGET/'protocol.json')
    original=a.read(a.TARGET/'joint_confirmation_binding.json')
    ours=a.read(a.HERE/'joint_final_audit.json');root=a.read(a.TARGET/'runs/independent_audit.json')
    assert root['source_sha256']==a.sha(a.TARGET/'audit.py') and root['data']==data.fingerprint
    assert root['input_manifest_sha256']==a.sha(a.TARGET/'audit_packet.json')
    timestamp=a.read(a.TARGET/'runs/timestamp_audit.json');assert timestamp['source_sha256']==a.sha(a.TARGET/'timestamp_audit.py')
    for r in ours['results']:
        assert r['root_independent_audit_matches']
        for rule,view in r['unique_timestamp_views'].items():
            match=next(x for x in timestamp['results'] if x['name']=='joint_'+r['name'] and x['rule']==rule)
            assert abs(view['mean_gain_percent']-match['mean_gain_percent'])<1e-9
            for k in a.METRICS:assert abs(view['metric_gain_percent'][k]-match['metric_gain_percent'][k])<1e-9
            assert timestamp['choices'][rule]['unique_timestamps']==view['unique_timestamps']==1152
            assert timestamp['choices'][rule]['lead_mean']==view['mean_zero_based_lead']
    seedp=a.read(a.TARGET/'seed_audit_protocol.json');seedr=a.read(a.TARGET/'runs/seed_audit.json')
    assert seedp['source_sha256']==a.sha(a.TARGET/'seed_audit.py')
    assert seedp['joint_frozen_sha256']==a.sha(a.TARGET/'runs/joint_frozen.json')
    assert seedr['protocol_sha256']==a.sha(a.TARGET/'seed_audit_protocol.json') and seedr['selection_unchanged'] is True
    rows=[]
    for item in seedr['bindings']:
        seed=item['seed'];binding=item['binding'];assert seed in seedp['seeds']
        assert len(binding['candidates'])==len(original['candidates'])
        for prior,extra in zip(original['candidates'],binding['candidates']):
            assert all(prior[k]==extra[k] for k in prior if k!='predictions')
            if extra['family']!='pure':assert prior['predictions']==extra['predictions']
            else:
                for o in a.ALL+[1728]:
                    expected=a.PARENT/f'lstm_midband_next/runs/final/{extra["upstream_candidate"]}/{seed}/{o}.npy'
                    assert (a.PARENT/extra['predictions'][str(o)]['path']).resolve()==expected.resolve()
                    assert a.sha(expected)==extra['predictions'][str(o)]['sha256']
        for recipe in f['selected']:
            ratios=[];maxseed42diff=0.
            claimed=next(r for r in seedr['results'] if r['name']==recipe['name'] and r['seed']==seed)
            for o in a.ALL+[1728]:
                p,_=a.reconstruct(recipe,o,binding,protocol)
                if seed=='42':
                    canonical=np.load(a.TARGET/f'runs/joint_final/{recipe["name"]}/{o}.npy',allow_pickle=False)
                    diff=float(abs(p-canonical).max());assert diff<1e-7;maxseed42diff=max(maxseed42diff,diff)
                if o==1728:continue
                y=data.values[o:o+289];r=a.metric(y,p)/a.metric(y,a.baseline(o,protocol));ratios.append(r)
                expected=next(row for row in claimed['all_six']['folds'] if row['origin']==o)['current']['ratios']
                np.testing.assert_allclose(r,expected,rtol=1e-12)
            computed=a.summarize(ratios);target=claimed['all_six']['current']
            assert abs(computed['mean_gain_percent']-target['mean_gain_percent'])<1e-9
            for k in a.METRICS:assert abs(computed['metric_gain_percent'][k]-target['metric_gain_percent'][k])<1e-9
            rows.append({'name':recipe['name'],'seed':seed,'all_six':computed,'seed42_reconstruction_max_abs':maxseed42diff if seed=='42' else None})
    decision=a.read(a.TARGET/'runs/retention_decision.json')
    assert decision['current_reference']=='asinh_c288_q35_mean' and decision['candidate']['name']=='joint_all_g5_weakest' and decision['preferred']=='five'
    preferred=[r for r in root['results'] if r['preferred_five'] and r['route']!='pure_only']
    assert max(preferred,key=lambda r:r['current']['mean_gain_percent'])['name']==decision['candidate']['name']
    record={'source_sha256':a.sha(__file__),'all_chain_hashes_verified':True,'root_audit_matches':True,'timestamp_audit_matches':True,
            'seed_audit_matches':True,'seed_scope':'Only the two pure LSTM candidates change seeds. Current asinh, fusion/shape experts, coefficients and calibration stay fixed.',
            'seed_results':rows,'retention_unchanged':decision['candidate']['name'],
            'caution':'The weakest candidate seed2026 has MAPE mean deterioration. Equal-average diagnostic must not be promoted under this protocol. Repeatedly exposed historical windows are not blind evidence.',
            'created_epoch':time.time()}
    a.write(a.HERE/'cross_consistency.json',record)
    print('All root cross-consistency checks passed; retention unchanged; no frozen source edits.')

if __name__=='__main__':main()
