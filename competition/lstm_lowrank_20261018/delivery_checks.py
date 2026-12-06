"""Validate executed notebook, NumPy replay and isolated training-input mirror."""
import argparse,hashlib,json,platform
from importlib.metadata import version
from pathlib import Path
import nbformat
import numpy as np
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(replay_file,mirror):
    path=ROOT/'output/jupyter-notebook/spatial-regularization.ipynb';nb=nbformat.read(path,as_version=4);nbformat.validate(nb)
    code=[c for c in nb.cells if c.cell_type=='code'];assert all(c.execution_count is not None for c in code)
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    summary=json.loads((ROOT/'runs/delivery_summary.json').read_text());identifier=summary['best_orthogonal_diagnostic_id']
    saved=ROOT/f'runs/development_mean/{identifier}/720.npy';np.testing.assert_array_equal(np.load(replay_file,allow_pickle=False),np.load(saved,allow_pickle=False))
    copies=json.loads((Path(mirror)/'reproduction_inputs.json').read_text());assert not copies['trained_weights_or_new_predictions_copied']
    for n,h in copies['copied_sha256'].items():assert sha(Path(mirror)/n)==h
    result={'notebook_sha256':sha(path),'notebook_cells':len(nb.cells),'executed_code_cells':len(code),'execution_errors':0,'exact_numpy_mean_replay_sha256':sha(replay_file),'fresh_mirror_inputs':len(copies['copied_sha256']),'trained_weights_copied_to_mirror':False,'local_python':platform.python_version(),'dependencies':{n:version(n) for n in ['numpy','pandas','torch','nbformat','nbclient','matplotlib']}}
    (ROOT/'runs/delivery_checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replay-file',required=True);p.add_argument('--mirror',required=True);v=p.parse_args();main(v.replay_file,v.mirror)
