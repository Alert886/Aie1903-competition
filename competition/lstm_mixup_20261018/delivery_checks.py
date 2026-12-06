"""Validate notebook execution, isolated-copy identity and public CPU replay output."""
import argparse,json,platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import nbformat
import mixup as m


def main(replay_file,reproduction_project):
    m.validate();nbpath=m.ROOT/'output/jupyter-notebook/mixup.ipynb';nb=nbformat.read(nbpath,as_version=4);nbformat.validate(nb)
    code=[c for c in nb.cells if c.cell_type=='code'];assert all(c.execution_count is not None for c in code)
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    p=np.load(replay_file);saved=np.load(m.ROOT/'runs/models/normal_similar08/42/720/prediction0100.npy')
    assert p.shape==saved.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
    project=Path(reproduction_project)
    for rel,h in m.stamp().items():assert m.a.sha(project/rel)==h
    report={'sources':m.stamp(),'check_script_sha256':m.a.sha(__file__),
        'notebook_sha256':m.a.sha(nbpath),'notebook_cells':len(nb.cells),'executed_code_cells':len(code),'notebook_errors':0,
        'isolated_project_registered_sources_valid':True,'cpu_replay_config':'normal_similar08_step100_origin720',
        'cpu_replay_sha256':m.a.sha(replay_file),'cpu_replay_max_abs_cuda_delta':float(np.max(np.abs(p-saved))),
        'cpu_cuda_kernel_differences_are_not_claimed_bitwise_equal':True,
        'local_python':platform.python_version(),'notebook_dependencies':{p:version(p) for p in ['nbformat','nbclient','ipykernel','numpy','pandas','matplotlib','torch']}}
    m.a.write_json(m.ROOT/'runs/delivery_checks.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replay-file',required=True);p.add_argument('--reproduction-project',required=True)
    args=p.parse_args();main(args.replay_file,args.reproduction_project)
