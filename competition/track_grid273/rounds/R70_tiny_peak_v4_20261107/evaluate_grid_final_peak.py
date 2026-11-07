"""Add causally trained hierarchical residual experts to the two-family search."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import evaluate_grid_hazard_peak as study
from experiment import sha,write

original_options=study.build_options

def augmented_options(root,origin,base,calibration):
    pool,audit=original_options(root,origin,base)
    for ridge in (.003,.03):
        for step in (200,600):
            stem=f'ridge{ridge}_{step}'
            folder=calibration/str(origin)
            meta=json.loads((folder/(stem+'.json')).read_text())
            assert meta['max_label']<origin and meta['future_feature_mutation_equal']
            assert 'RTX 5090' in meta['gpu'] and meta['parameter_delta_l2']>0
            assert sha(folder/(stem+'.pt'))==meta['checkpoint_sha256']
            assert sha(folder/(stem+'.npy'))==meta['prediction_sha256']
            delta=np.load(folder/(stem+'.npy'),allow_pickle=False)
            assert delta.shape==(289,273,3) and np.isfinite(delta).all()
            for index,head in enumerate(('mae','rmse','joint')):
                pool[f'shared_calibration_{stem}_{head}']=np.maximum(base+delta[...,index],1.)
            meta=dict(meta,checkpoint_path=str(folder/(stem+'.pt')),prediction_path=str(folder/(stem+'.npy')))
            audit['calibration_'+stem]=meta
    return pool,audit

def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--calibration',type=Path,required=True)
    extra,remaining=p.parse_known_args()
    study.build_options=lambda root,o,base:augmented_options(root,o,base,extra.calibration)
    dependency=sha(Path(study.__file__))
    study.__file__=__file__
    sys.argv=[sys.argv[0],*remaining]
    study.main()
    out=Path(remaining[remaining.index('--output')+1])
    recipe=dict(calibration=str(extra.calibration),plan_sha256=sha(extra.calibration/'plan.json'),
                selection_dependency_sha256=dependency,source_sha256=sha(Path(__file__)))
    path=out/'calibration_recipe.json'
    if path.exists():
        assert json.loads(path.read_text())==recipe
    else:
        write(path,recipe)

if __name__=='__main__':main()
