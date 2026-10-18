"""Bind a compact exact replay only after the retained candidate passed audits."""
from pathlib import Path
import json,time,sys
import numpy as np
import confirm_joint as c
j=c.j;R=j.R;P=j.P;e=j.e;t=j.t

def main():
    assert j.read(R/'joint_final_audit.json')['passed']
    s=j.read(R/'round_summary.json');results=j.read(R/'joint_confirmation.json')
    row=next(r for r in results['rows'] if r['name']==s['retained_upgrade'])
    assert row['qualifies_upgrade'] and row['name']==j.read(R/'joint_frozen.json')['selected'][0]['name']
    recipe=row['recipe'];assert recipe['group']=='distribution'
    data=t.c.Data();sources=[R/'predict_frozen.py',P/'distribution_shape_20261018/experiment.py',
        P/'distribution_shape_20261018/protocol.json',R/'joint_protocol.json',R/'joint_frozen.json',R/'global_frozen.json',
        R/'joint_confirmation.json',R/'joint_final_audit.json',R/'round_summary.json']
    origins={}
    for o in e.ALL+[1728]:
        origins[str(o)]=dict(baseline=dict(path=(e.G/f'{o}.npy').relative_to(P).as_posix(),sha256=j.sha(e.G/f'{o}.npy')),
            expected_prediction=row['files'][str(o)],timestamps=data.timestamps[o:o+289].strftime('%Y-%m-%d %H:%M:%S').tolist())
    manifest=dict(created_unix=time.time(),candidate=row['name'],directions=recipe['directions'],coefficients=recipe['coefficients'],
        required_source_sha256={p.relative_to(P).as_posix():j.sha(p) for p in sources},
        training_data=dict(path=e.TRAIN.relative_to(P).as_posix(),sha256=j.sha(e.TRAIN)),origins=origins,columns=data.columns,
        official_csv_sha256=row['official_csv']['sha256'],official_csv_path=row['official_csv']['path'],
        semantics='Exact frozen-cache replay at registered origins; no model training, parameter refitting, GPU, downloads or competition submission. Requires prior stable cached predictions plus published training data.')
    j.write(R/'replay_manifest.json',manifest)
    sys.path.insert(0,str(R));import predict_frozen as replay
    # Module name can already refer to the older gate exporter imported by other scripts.
    import importlib.util
    spec=importlib.util.spec_from_file_location('temporal_replay_check',R/'predict_frozen.py');replay=importlib.util.module_from_spec(spec);spec.loader.exec_module(replay)
    m=replay.load_manifest();checks=[]
    for o in e.ALL+[1728]:
        p=replay.rebuild(o,m);expected=np.load(P/row['files'][str(o)]['path'],allow_pickle=False)
        assert np.array_equal(p,expected);checks.append(dict(origin=o,max_abs=0))
    path=R/'runs/replayed_primary.csv';replay.save_csv(path,replay.rebuild(1728,m),m['origins']['1728'],m['columns'])
    assert j.sha(path)==row['official_csv']['sha256']
    times=[]
    for _ in range(20):
        start=time.perf_counter();replay.rebuild(1728,m);times.append(time.perf_counter()-start)
    j.write(R/'replay_verification.json',dict(passed=True,cases=checks,official_csv_byte_exact=True,
        official_csv_sha256=j.sha(path),manifest_sha256=j.sha(R/'replay_manifest.json'),
        warm_CPU_replay=dict(repetitions=20,median_seconds=float(np.median(times)),P95_seconds=float(np.quantile(times,.95)),
            scope='Full additional shape replay including reading its training CSV and cached arrays; excludes original stable model inference and one-time manifest checksum verification'),
        no_new_model_inference=True))
    print('REPLAY_PASS',row['name'],j.sha(path),float(np.median(times)))

if __name__=='__main__':main()
