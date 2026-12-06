"""Bind only compact replay inputs and independently exercise the CLI."""
import subprocess,sys
import gate as g
import predict_frozen as replay
def record(path):return dict(path=path.relative_to(g.PROJECT).as_posix(),sha256=g.c.sha(path),bytes=path.stat().st_size)
def main():
    frozen=g.frozen();confirmation=g.read(g.ROOT/'runs/confirmation.json');chosen=frozen['selected'][0]
    row=next(r for r in confirmation['candidates'] if r['name']==chosen['name'])
    official=g.read(g.ROOT/'runs/official_exports.json');export=next(r for r in official['candidates'] if r['name']==chosen['name'])
    assert row['all']['eligible'] and row['all']['preferred'] and chosen['coefficients'][1]==0.
    origins={}
    for o in g.c.ALL+[1728]:
        pred=g.TOTO/'runs_v2/forecasts/raw_joint_c576'/f'{o}.npy'
        origins[str(o)]=dict(baseline=record(g.c.BASE/f'{o}.npy'),toto_joint=record(pred),
            toto_metadata=record(pred.with_suffix('.json')),expected_candidate=row['predictions'][str(o)])
    source_files=[g.ROOT/'predict_frozen.py',g.ROOT/'runs/frozen.json',g.ROOT/'protocol.json',g.TOTO/'protocol_v2.json']
    m=dict(schema=1,candidate=chosen['name'],coefficients=chosen['coefficients'],gate=chosen['gate'],
        baseline=g.c.BASE.relative_to(g.PROJECT).as_posix(),origins=origins,columns=g.c.Data().columns,
        timeline_start=str(g.c.Data().timestamps[0]),frequency_minutes=5,official_csv=export['official_csv'],
        required_source_sha256={p.relative_to(g.PROJECT).as_posix():g.c.sha(p) for p in source_files},
        confirmation_sha256=g.c.sha(g.ROOT/'runs/confirmation.json'),official_export_sha256=g.c.sha(g.ROOT/'runs/official_exports.json'),
        requires_search_cache=False,requires_torch=False,requires_training_data=False,requires_numpy=True,
        reference_candidate_files_required=True,nonzero_experts=['Toto raw_joint_c576 q0.5'],zero_expert_omitted='Toto raw_uni_c576 q0.3',
        official_template_shape=[289,218],post_confirmation_exploration=True,independent_blind_validation=False)
    g.write(g.ROOT/'replay_manifest.json',m)
    bound=replay.load_manifest();checks=[]
    for o in g.c.ALL+[1728]:
        p,ts,cols,error=replay.rebuild(o,bound)
        checks.append(dict(origin=o,maximum_float64_difference=error,shape=list(p.shape),first_timestamp=ts[0],last_timestamp=ts[-1]))
    dest=g.ROOT/'runs/replay_check/candidate_official.csv'
    if not dest.exists():subprocess.run([sys.executable,str(g.ROOT/'predict_frozen.py'),'--origin','1728','--output',str(dest)],check=True)
    assert g.c.sha(dest)==export['official_csv']['sha256']
    # Existing-output refusal must happen before touching/replacing its bytes.
    result=subprocess.run([sys.executable,str(g.ROOT/'predict_frozen.py'),'--origin','1728','--output',str(dest)],capture_output=True,text=True)
    assert result.returncode!=0 and g.c.sha(dest)==export['official_csv']['sha256']
    required_binary={}
    for entry in origins.values():
        for key in ['baseline','toto_joint','expected_candidate']:
            v=entry[key];required_binary[v['path']]=v['sha256']
    g.write(g.ROOT/'runs/replay_audit.json',dict(passed=True,candidate=chosen['name'],replay_manifest_sha256=g.c.sha(g.ROOT/'replay_manifest.json'),
        checks=checks,official_CSV_byte_exact=True,official_CSV_sha256=g.c.sha(dest),existing_output_rejected_without_change=True,
        needed_binary_files=required_binary,needed_Toto_metadata=[e['toto_metadata']['path'] for e in origins.values()],
        historical_post_confirmation_exploration=True))
    print('REPLAY_AUDIT_PASS',len(checks),'origins;',len(required_binary),'binary files',flush=True)
if __name__=='__main__':main()
