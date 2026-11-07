"""Compare the original conservative rule with a separately declared average-first rule."""
import argparse,json,sys,shutil
from pathlib import Path
import numpy as np
import evaluate_grid_hazard_peak as study
from experiment import NAMES,sha,write

def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--mode',choices=('balanced','overall'),required=True)
    extra,rest=p.parse_known_args();original_source=sha(Path(study.__file__))
    if extra.mode=='overall':
        study.PROFILES={
          'overall_half':(np.array([.005,.005,0.,.005,.005]),np.array([.01,.01,.005,.01,.01])),
          'overall_one':(np.array([.01,.01,0.,.01,.01]),np.array([.015,.015,.005,.015,.015])),
          'overall_two':(np.array([.02,.02,0.,.02,.02]),np.array([.025,.025,.005,.025,.025])),
        }
        study.accepted=lambda score:bool(score['mean_gain_pct']>=1. and min(score['gains_pct'][k] for k in (NAMES[0],NAMES[1],NAMES[3],NAMES[4]))>=-2.)
    study.__file__=__file__;sys.argv=[sys.argv[0],*rest];study.main()
    out=Path(rest[rest.index('--output')+1])
    config=dict(mode=extra.mode,source_sha256=sha(Path(__file__)),selection_dependency_sha256=original_source,
        criteria=dict(min_mean_gain_pct=1. if extra.mode=='overall' else .5,
          max_mae_rmse_increase_pct=2. if extra.mode=='overall' else .2,
          max_masked_increase_pct=2. if extra.mode=='overall' else .4),reference='V4')
    path=out/'coverage_selection_config.json'
    if path.exists():assert json.loads(path.read_text())==config
    else:write(path,config)
    csv=out/'grid273_TINY_PEAK_V4.csv'
    if rest[rest.index('--stage')+1]=='formal':
        target=out/f'grid273_COVERAGE_V5_{extra.mode.upper()}.csv';shutil.copyfile(csv,target)
if __name__=='__main__':main()
