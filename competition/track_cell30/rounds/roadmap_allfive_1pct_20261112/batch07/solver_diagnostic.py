"""Reproduce the post-hoc first-order necessary feasibility check only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch06'))
import signed_teacher as s
from common import *
import pandas as pd
from scipy.optimize import linprog

def main():
    root=Path(__file__).resolve().parent.parent
    frame=pd.read_csv(s.t.ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    records={}
    for folder,arms in [('batch05',('matched','native21')),('batch07',('visible',))]:
        with np.load(root/folder/'fit_heads.npz',allow_pickle=False) as bank:
            for arm in arms:
                risks=[s.SignedRisk(s.t.truth(o,frame),s.t.load_base(o),bank[str(o) if arm=='visible' else f'{o}_{arm}']) for o in s.t.FIT]
                a=np.vstack([np.c_[r.evaluate(np.zeros(10))[1],np.ones(5)] for r in risks]+[np.r_[np.ones(10),0][None]])
                b=np.r_[*[-r.evaluate(np.zeros(10))[0] for r in risks],1.]
                fit=linprog(np.r_[np.zeros(10),-1.],A_ub=a,b_ub=b,bounds=[(0,.5)]*10+[(0,.1)],method='highs')
                records[folder+'_'+arm]={'success':bool(fit.success),'first_order_common_gain_upper_pct':float(100*fit.x[-1]) if fit.success else None,'status':fit.message}
    print(json.dumps(records,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
