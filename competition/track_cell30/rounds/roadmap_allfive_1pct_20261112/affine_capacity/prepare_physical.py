import json
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
REF=HERE.parent.parent/'guarded_affine_weekday_20261109/references'
if __name__=='__main__':
    path=HERE/'physical_inputs.npz'
    if path.exists():raise FileExistsError(path)
    plan=json.loads((REF/'plan.json').read_text(encoding='utf-8'))
    p=np.stack([pd.read_csv(REF/'inputs'/r['filename'],index_col=0).to_numpy(float).ravel() for r in plan['inputs']])
    second=pd.read_csv(REF/'CELL30_20261108_SECOND_GUARDED.csv',index_col=0).to_numpy(float).ravel()
    r=np.array([x['metrics'][1] for x in plan['inputs']]);base=next(i for i,v in enumerate(plan['inputs']) if v['name']=='R65_weekend')
    np.savez_compressed(path,p=p,second=second,r=r,base=base)
    print('Prepared scored forecast moments only; no observations.')
