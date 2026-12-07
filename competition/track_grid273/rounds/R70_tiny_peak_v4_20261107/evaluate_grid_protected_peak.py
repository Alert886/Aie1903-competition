"""Preserve V3 forecasts >=1m while tapering new expert corrections above 900k."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import evaluate_grid_hazard_peak as study
from evaluate_grid_final_peak import augmented_options
from experiment import sha,write

def protected_options(root,origin,base,calibration):
    pool,audit=augmented_options(root,origin,base,calibration)
    gate=np.clip((1e6-base)/1e5,0.,1.)
    return {n:np.maximum(base+gate*(p-base),1.) for n,p in pool.items()},audit

def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--calibration',type=Path,required=True)
    extra,remaining=p.parse_known_args()
    study.build_options=lambda root,o,base:protected_options(root,o,base,extra.calibration)
    dependency=sha(Path(study.__file__))
    study.__file__=__file__
    sys.argv=[sys.argv[0],*remaining];study.main()
    out=Path(remaining[remaining.index('--output')+1])
    recipe=dict(calibration=str(extra.calibration),plan_sha256=sha(extra.calibration/'plan.json'),
                peak_preserved_at=1e6,taper_starts_at=9e5,selection_dependency_sha256=dependency,
                source_sha256=sha(Path(__file__)))
    path=out/'protected_recipe.json'
    if path.exists():assert json.loads(path.read_text())==recipe
    else:write(path,recipe)

if __name__=='__main__':main()
