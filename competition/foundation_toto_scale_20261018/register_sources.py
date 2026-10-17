"""Bind final implementation and fixed DEV inputs before any 2.5B inference."""
from pathlib import Path
import json,hashlib,time,ast
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    assert not (ROOT/'source_registration.json').exists();assert not (ROOT/'runs/forecasts').exists()
    protocol=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    sources=[ROOT/'run_scale.py',ROOT/'fit_scale.py',Path(__file__),PROJECT/'branch_transfer_20261018/branch.py',PROJECT/'innovation_20261018/common.py',PROJECT/'lstm_scratch/lstm_lab/core.py']
    for p in sources:ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
    hashes={p.relative_to(PROJECT).as_posix():sha(p) for p in sources};hashes.update(protocol['source_dependencies_sha256'])
    inputs={}
    for o in protocol['development']:
        small=PROJECT/'foundation_toto_20261018/runs_v2/forecasts/raw_joint_c576'/f'{o}.npy'
        for p in [small,small.with_suffix('.json'),PROJECT/protocol['original_target']/f'{o}.npy',PROJECT/protocol['published_reference']/f'{o}.npy']:inputs[p.relative_to(PROJECT).as_posix()]=sha(p)
    value=dict(created_unix=time.time(),protocol_sha256=sha(ROOT/'protocol.json'),source_sha256=hashes,development_input_sha256=inputs,new_model_forecast_not_yet_read=True,CPU_only_registration=True)
    (ROOT/'source_registration.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    print('SOURCE_REGISTRATION',sha(ROOT/'source_registration.json'),flush=True)
if __name__=='__main__':main()
