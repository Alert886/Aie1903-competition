"""Fixed complementary mixtures; never select weights separately by outer interval."""
from round19_core import *

def run():
    aa={o:load(o) for o in ALL}
    anchors={
       'four_risks':'round18_centered_20261103/runs/distribution_c0.1_allow_mape',
       'time_balance':'round18_complement_20261103/runs/four_risks_0.5_time_mape',
       'masked_balance':'round18_complement_20261103/runs/four_risks_0.5_time_masked',
    }
    candidates=['project_parent_c0.025_mape','project_parent_c0.1_mape','benefit_s0.25_regression_soft','hier_grid_p0.01_b0.5_balanced_direct']
    rows=[]
    for anchor,folder in anchors.items():
        old={o:np.load(ROOT.parent/folder/f'prediction_{o}.npy') for o in ALL}
        for name in candidates:
            new={o:np.load(OUT/'runs'/name/f'prediction_{o}.npy') for o in ALL}
            for weight in [.1,.25,.5]:
                ps={o:(1-weight)*old[o]+weight*new[o] for o in ALL}
                rows.append(save(f'mix_{anchor}_{name}_w{weight}',ps,aa,anchor=folder,candidate=name,weight=weight,source=sha(__file__)))
    write(OUT/'mixture_screen.json',dict(rows=rows,complete=True))

if __name__=='__main__':run()
