"""Targeted follow-up to majority-class collapse, keeping ordered forecast thresholds."""
import round27_gate as gate
from round27_data import *
def main():
    root=OUT;dest=OUT/'anchored_gates';dest.mkdir(exist_ok=True)
    write(dest/'registration.json',dict(reason='Unconstrained classifier reduced middle recall; test bounded threshold shifts',
        configurations=4,log_shift_bound=.25,classifier_l2=.05,causal_source_selection=True,automatic_submission=False))
    # Use the original causal input loader, independent of this result directory.
    gate.OUT=dest
    gate.CONFIGS=[dict(name=f'anchored_b{budget}_{guard}',mode='anchored',budget=budget,guard=guard)
        for budget in [.1,.3] for guard in ['global','middle']]
    gate.run()
if __name__=='__main__':main()
