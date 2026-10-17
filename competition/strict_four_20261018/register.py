"""Register a distinct positive-margin experiment before fitting it."""
from pathlib import Path
import time,json,hashlib,sys
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'branch_transfer_20261018'))
import branch as b

def main():
    assert not (ROOT/'protocol.json').exists()
    source=P/'sundial_decision_20261018'
    old=b.read(source/'protocol.json')
    assert not b.read(source/'runs/frozen.json')['selected']
    assert b.read(source/'runs/independent_audit.json')['passed']
    paths=[ROOT/'fit.py',ROOT/'register.py',source/'protocol.json',source/'runs/frozen.json',
        source/'runs/independent_audit.json',source/'decision.py',P/'branch_transfer_20261018/branch.py',
        P/'innovation_20261018/common.py',P/'lstm_scratch/lstm_lab/core.py']
    inputs=list((source/'runs/forecasts').glob('*/*.npy'))+list((source/'runs/forecasts').glob('*/*.json'))
    inputs += [base/f'{o}.npy' for base in [b.G,b.c.BASE] for o in b.c.DEV]
    protocol=dict(created_unix=time.time(),data=b.c.Data().fingerprint,development=b.c.DEV,
        confirmation=b.c.CONF,final=1728,configs=old['configs'],decisions=old['decisions'],
        source_sha256={x.relative_to(P).as_posix():b.c.sha(x) for x in paths},
        input_sha256={x.relative_to(P).as_posix():b.c.sha(x) for x in inputs},
        motivation='Separate experiment after empty risk-decoder freeze: non-regression constraints can put an optimum on exactly zero improvement, incompatible with four strict metric wins. This is changed optimization, not reclassification of old zero gains.',
        margin_relative_error=1e-4,margin_percent=.01,
        constraints='Each protected DEVmean ratio vs published <=.9999; all5 or each4 subset. Thus every protected metric must improve at least .01%, well above numerical1e-8. All foldmetric guards vs both references remain1.02.',
        fixed_choices='One uniform margin, no margin grid or post-CONF revision. Same8 existing expert predictions, same48fits+6calibration controls, sameSLSQP/objective/bounds/regularizer. Zero initialization may be infeasible; optimizer must attain feasibility.',
        selection=old['selection'],prediction=old['prediction'],optimizer=old['optimizer'],
        confirmation_procedure='Freeze <=2 eligible distinct recipes. Generate only their fixed Sundial sample configs on CONF/final in new folders, never modify sealed original Sundial or decision directories. Decode with bound original decision.py. One fixed evaluation, no parameter adjustment.',
        statistical_disclosure='Adaptation motivated by observed DEV results. All historical intervals repeatedly exposed and overlap. Still exploratory; not an independent blind test.',
        no_competition_submission=True)
    b.write(ROOT/'protocol.json',protocol)
    print('REGISTERED_STRICT',b.c.sha(ROOT/'protocol.json'),flush=True)

if __name__=='__main__':main()
