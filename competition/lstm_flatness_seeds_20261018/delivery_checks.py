"""Record executed notebook, NumPy replay and fresh input-mirror validation."""
import argparse,hashlib,json,platform
from importlib.metadata import version
from pathlib import Path
import nbformat
import numpy as np
ROOT=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(replay_file,mirror):
    notebook=ROOT/'output/jupyter-notebook/seed-variance.ipynb';nb=nbformat.read(notebook,as_version=4);nbformat.validate(nb)
    code=[c for c in nb.cells if c.cell_type=='code'];assert all(c.execution_count is not None for c in code)
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    expected=ROOT/'runs/development_mean/candidate/720.npy';np.testing.assert_array_equal(np.load(replay_file,allow_pickle=False),np.load(expected,allow_pickle=False))
    copies=json.loads((Path(mirror)/'reproduction_inputs.json').read_text())
    assert not copies['new_seed_weights_or_results_copied'] and copies['old_seed42_models_intentionally_reused']==6
    for name,h in copies['copied_sha256'].items():assert sha(Path(mirror)/name)==h
    report={'notebook_sha256':sha(notebook),'notebook_cells':len(nb.cells),'executed_code_cells':len(code),'execution_errors':0,
            'exact_numpy_mean_replay_sha256':sha(replay_file),'fresh_mirror_inputs':len(copies['copied_sha256']),
            'new_seed_weights_copied_to_mirror':False,'local_python':platform.python_version(),
            'dependencies':{name:version(name) for name in ['numpy','pandas','nbformat','nbclient','matplotlib']}}
    (ROOT/'runs/delivery_checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replay-file',required=True);p.add_argument('--mirror',required=True);args=p.parse_args();main(args.replay_file,args.mirror)
