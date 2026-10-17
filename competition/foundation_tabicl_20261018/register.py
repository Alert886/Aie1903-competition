"""Register approved finite matrix and source before any model predictions."""
from pathlib import Path
import json,sys,time,hashlib
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'innovation_20261018'));import common as c
def main():
    assert not (ROOT/'protocol.json').exists() and not (ROOT/'source_registration.json').exists()
    p=json.loads((ROOT/'proposal.json').read_text(encoding='utf-8'));p['status']='registered_approved_before_predictions';p['registered_unix']=time.time();p['data']=c.Data().fingerprint
    p['structures']=[family+'_'+cfg['name'] for family in ['tabicl','lightgbm'] for cfg in p['inputs']]
    p['control_interpretation']='All four feature-matched LightGBM-L1 directions may be retained under identical rules; if a tree wins, credit the time-feature regression control, not the TabICL foundation model.'
    p['approval_record']='Parent explicitly approved fourTabICL/fourmatchedL1/sixcalibration total54 fits, fixed median nonnegative projection, public checkpoint download and isolated CPU smoke. GPU remains separately scheduled.'
    c.write_json(ROOT/'protocol.json',p)
    own=['run_tabicl.py','support.py','fit_tabicl.py','register.py','build_fit.py']
    paths=[ROOT/n for n in own]+[P/'innovation_20261018/common.py',P/'branch_transfer_20261018/branch.py',P/'lstm_scratch/lstm_lab/core.py']
    c.write_json(ROOT/'source_registration.json',dict(created_unix=time.time(),protocol_sha256=c.sha(ROOT/'protocol.json'),proposal_sha256=c.sha(ROOT/'proposal.json'),source_sha256={x.relative_to(P).as_posix():c.sha(x) for x in paths},official_wheel_sha256=p['code']['wheel_sha256'],model_sha256=p['model']['sha256'],no_prediction_or_score_read=True))
    print('REGISTERED',c.sha(ROOT/'protocol.json'),c.sha(ROOT/'source_registration.json'))
if __name__=='__main__':main()
