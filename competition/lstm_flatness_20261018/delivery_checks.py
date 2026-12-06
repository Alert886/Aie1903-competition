"""Validate CPU replay/isolated copy/notebook, then write compact delivery summary."""
import argparse,json,platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import nbformat
import flatness as f


def main(replay_file,reproduction_project):
    f.validate();nbpath=f.ROOT/'output/jupyter-notebook/flatness.ipynb';nb=nbformat.read(nbpath,as_version=4);nbformat.validate(nb)
    code=[c for c in nb.cells if c.cell_type=='code'];assert all(c.execution_count is not None for c in code)
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    pred=np.load(replay_file);saved=np.load(f.ROOT/'runs/models/normal_sam005/42/720/swa50_0600.npy')
    assert pred.shape==saved.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
    project=Path(reproduction_project)
    for name,h in f.stamp().items():assert f.a.sha(project/name)==h
    checks={'sources':f.stamp(),'script_sha256':f.a.sha(__file__),'notebook_sha256':f.a.sha(nbpath),
        'notebook_cells':len(nb.cells),'executed_code_cells':len(code),'notebook_errors':0,
        'isolated_project_registered_sources_valid':True,'cpu_replay_sha256':f.a.sha(replay_file),
        'cpu_replay_max_abs_cuda_delta':float(np.max(np.abs(pred-saved))),
        'cpu_cuda_not_claimed_bitwise_equal':True,'local_python':platform.python_version(),
        'local_dependencies':{name:version(name) for name in ['nbformat','nbclient','ipykernel','numpy','pandas','matplotlib','torch']}}
    f.a.write_json(f.ROOT/'runs/delivery_checks.json',checks)
    summary=f.a.read_json(f.ROOT/'runs/summary.json');budget=f.a.read_json(f.ROOT/'runs/budget.json');audit=f.a.read_json(f.ROOT/'runs/audit_cuda.json')
    best=summary['best_overall_diagnostic']
    delivered={'registered_sources':f.stamp(),'candidate_count':36,'diagnostic_only_count':4,'development':f.DEV,
        'frozen_ids':summary['frozen_ids'],'decision':'No upgrade; empty freeze stops before CONF/seeds/1728',
        'best_diagnostic_id':best['id'],'best_comparisons':best['comparisons'],
        'matched_control_gains_are_not_bestpure_gains':True,'confirmation_evaluated':False,
        'official_candidate_csv_created':False,'gpu_charged_seconds':budget['charged_seconds'],
        'gpu_hours':budget['charged_seconds']/3600,'cuda_reload_count':audit['prediction_count'],
        'cuda_reload_max_abs_error':max(c['max_abs_reload_error'] for c in audit['checks']),
        'canonical_comparison_count':len(audit['canonical_comparisons']),
        'notebook_sha256':checks['notebook_sha256'],'cpu_replay_max_abs_cuda_delta':checks['cpu_replay_max_abs_cuda_delta'],
        'limits':'DEV only, historically exposed overlapping windows, one selection seed; no measured loss-landscape geometry or cross-platform training determinism claim'}
    f.a.write_json(f.ROOT/'runs/delivery_summary.json',delivered)
    print(json.dumps({'checks_passed':True,'cuda_models':audit['prediction_count'],'cpu_delta':checks['cpu_replay_max_abs_cuda_delta'],'gpu_seconds':budget['charged_seconds']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replay-file',required=True);p.add_argument('--reproduction-project',required=True);args=p.parse_args()
    main(args.replay_file,args.reproduction_project)
