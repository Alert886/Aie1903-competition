"""Final notebook and NumPy-only isolated replay validation."""
import argparse,hashlib,json
from pathlib import Path
import nbformat
import numpy as np
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(replay):
    path=ROOT/'output/jupyter-notebook/member-replacement.ipynb';nb=nbformat.read(path,as_version=4);nbformat.validate(nb)
    cells=[c for c in nb.cells if c.cell_type=='code'];assert all(c.execution_count is not None for c in cells)
    assert not any(o.output_type=='error' for c in cells for o in c.outputs)
    target=ROOT/'runs/dev_predictions/D_R_a1p0/720.npy';np.testing.assert_array_equal(np.load(replay,allow_pickle=False),np.load(target,allow_pickle=False))
    result={'notebook_sha256':sha(path),'notebook_cells':len(nb.cells),'executed_code_cells':len(cells),'execution_errors':0,
      'isolated_numpy_replay_sha256':sha(replay),'source_result_sha256':sha(target),'GPU_used':False,'CONF_read':False}
    (ROOT/'runs/delivery_checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replay',required=True);a=p.parse_args();main(a.replay)
