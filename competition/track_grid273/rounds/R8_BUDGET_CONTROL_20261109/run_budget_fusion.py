"""Explicit training-budget control with the original constrained fusion solver."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--gridroot',type=Path,required=True);a=ap.parse_args()
    sys.path.insert(0,str(a.gridroot/'input'));import fuse_r8_v5 as fuse
    aligned=a.root/'r8_budget_aligned';shutil.copyfile(aligned/'AUDIT.json',aligned/'audit.json')
    fuse.PROFILES['overall_five']=(np.array([.02,.02,0.,.02,.02]),np.array([.025,.025,.005,.025,.025]),.05)
    entry=dict(wrapper_source_sha256=sha(Path(__file__)),original_solver_source_sha256=sha(a.gridroot/'input/fuse_r8_v5.py'),
               r8_training_control_audit_sha256=sha(aligned/'AUDIT.json'),explicit_added_profile='overall_five: same metric guards as overall_two, formal movement budget5% instead of2%',
               formal_r8_weights_changed=False,official_result=None)
    (a.root/'BUDGET_FUSION_ENTRYPOINT.json').write_text(json.dumps(entry,indent=2)+'\n')
    output=a.root/'r8_v5_budget_fusion'
    sys.argv=[str(a.gridroot/'input/fuse_r8_v5.py'),'--data',str(a.gridroot/'input/data'),
              '--reference',str(a.gridroot/'v5_reference_windows_20261107'),'--r8',str(aligned),'--output',str(output)]
    fuse.main()
    if (output/'grid273_R8_V5_FUSION_V6.csv').exists():
        dest=output/'grid273_R70_R8_BUDGET_FUSION_V12.csv';shutil.copyfile(output/'grid273_R8_V5_FUSION_V6.csv',dest)
        print(json.dumps(dict(new_filename=dest.name,sha256=sha(dest))),flush=True)
if __name__=='__main__':main()
