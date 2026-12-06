"""Independent recomputation of both agents' frozen candidates; no fitting."""
from pathlib import Path
import numpy as np
from audit_candidates import HERE, DEV, CONFIRM, ORIGINS, audit, write_json

def main():
    results=[]
    diverse=HERE.parent/'fusion_balanced/followup_diverse'
    import json
    frozen=json.loads((diverse/'runs/frozen.json').read_text(encoding='utf-8'))
    for row in frozen['selected']:
        name=row['name']
        pp={o:np.load(diverse/f'runs/{"development" if o in DEV else "confirmation"}/{name}/{o}.npy') for o in ORIGINS}
        results.append(audit(pp,name,bootstrap=name=='linear_l1_l7_n150_joint5'))
    frozen=json.loads((HERE/'runs/joint_frozen.json').read_text(encoding='utf-8'))
    for row in frozen['selected']:
        name=row['name']
        pp={o:np.load(HERE/f'runs/joint_{"development" if o in DEV else "confirmation"}/{name}/{o}.npy') for o in ORIGINS}
        results.append(audit(pp,name,bootstrap=False))
    write_json(HERE/'runs/independent_review.json',results)

if __name__=='__main__':main()
