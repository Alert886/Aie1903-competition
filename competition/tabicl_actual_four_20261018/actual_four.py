"""Post-DEV fixed-proposal check: actual user criteria, no new optimization."""
from pathlib import Path
import sys,time,argparse
sys.dont_write_bytecode=True
import numpy as np
R=Path(__file__).resolve().parent;P=R.parent;OLD=P/'foundation_tabicl_20261018'
sys.path.insert(0,str(OLD));import fit_tabicl as old
c=old.c;read=old.read;write=old.write

def pool():
    rows=read(OLD/'runs/development.json')['candidates'];result=[]
    for row in rows:
        w,cal=row['coefficients']
        if np.isfinite([w,cal]).all() and 0<=w<=.6 and -.005<=cal<=.005 and not row['valid'] and row['target']['eligible'] and row['published']['eligible']:result.append(row)
    return sorted(result,key=lambda r:(r['published']['metric_wins']!=5,-round(r['target']['mean_gain_percent'],7),sum(x*x for x in r['coefficients']),r['name']))

def register():
    assert not (R/'protocol.json').exists();old.frozen();audit=read(OLD/'runs/development_audit.json');assert audit['passed'] and audit['confirmation_pending']
    proposals=pool();assert len(proposals)==5;row=proposals[0];assert row['structure']=='lightgbm_raw_c576'
    row=dict(row,eligible_for_freeze=True,original_solver_eligible_for_freeze=False,selection_basis='One existing bounded coefficient proposal; actual user rule, no optimizer-convergence or .01% per-metric requirement')
    paths=[R/n for n in ['actual_four.py','infer_cpu.py','audit.py']]+[OLD/n for n in ['protocol.json','source_registration.json','run_tabicl.py','support.py','fit_tabicl.py','audit_tabicl.py','runs/development.json','runs/frozen.json','runs/development_audit.json','environment_audit.json']]+[P/'innovation_20261018/common.py',P/'branch_transfer_20261018/branch.py',P/'lstm_scratch/lstm_lab/core.py']
    inputs=[p for o in c.DEV for p in [c.BASE/f'{o}.npy',old.G/f'{o}.npy',OLD/'runs/forecasts/lightgbm_raw_c576'/f'{o}.npy',OLD/'runs/forecasts/lightgbm_raw_c576'/f'{o}.json']]
    protocol=dict(created_unix=time.time(),data=c.Data().fingerprint,development=c.DEV,confirmation=c.CONF,final=1728,source_experiment=OLD.name,proposal=row,eligible_diagnostic_pool=[r['name'] for r in proposals],ranking='five actual published mean improvements first; descending round(target DEV mean gain,7); coefficient squared norm; name',disclosure='Registered after inspecting DEV, before this round CONF. Keep one already-computed fixed proposal excluded by original strict optimizer/margin gate. No refit; original experiment and freeze unchanged. This is not a converged optimum or independent blind validation.',original_optimizer_success=row['optimizer_success'],original_minimum_slack=row['minimum_slack'],acceptance='Both references: >=4 mean ratios<1-1e-8, overall ratio<1-1e-8, majority fold means<1-1e-8, max foldmetric<=1.02+1e-8. Bounds unchanged; no minimum .01% protected improvement.',no_new_fits=True,no_new_weight_search=True,post_DEV_exploration=True,CONF_not_read=True,independent_blind_validation=False,inference='CPU only. Exactly the original fixed LightGBM-L1 raw_c576 and original official prefix-only feature function. Generate one set of four future-origin experts shared with original two frozen proposals; no TabICL foundation inference.',sources={p.relative_to(P).as_posix():c.sha(p) for p in paths},inputs={p.relative_to(P).as_posix():c.sha(p) for p in inputs})
    write(R/'protocol.json',protocol);write(R/'runs/frozen.json',dict(created_unix=time.time(),protocol_sha256=c.sha(R/'protocol.json'),selected=[row],actual_four_only=True,no_new_confirmation_read=True))
    print('FIXED_PROPOSAL_FROZEN',row['name'],c.sha(R/'protocol.json'))

def guard():
    p=read(R/'protocol.json');f=read(R/'runs/frozen.json');assert f['protocol_sha256']==c.sha(R/'protocol.json') and p['data']==c.Data().fingerprint
    for key in ['sources','inputs']:
        for name,digest in p[key].items():assert c.sha(P/name)==digest,name
    assert f['selected']==[p['proposal']];return p,f

def predict(o):
    p,_=guard();recipe=p['proposal'];return old.predict(recipe,o)

def confirm():
    p,f=guard();assert not (R/'runs/confirmation.json').exists();assert read(R/'runs/model_verification.json')['passed']
    global_path=P/'structure_round_20261018/global_frozen.json';global_frozen=read(global_path)
    assert any(r['folder']==R.name and r['name']==p['proposal']['name'] for r in global_frozen['ordered_candidates'])
    inputs=[path for o in c.ALL+[1728] for path in [old.G/f'{o}.npy',c.BASE/f'{o}.npy',OLD/'runs/forecasts/lightgbm_raw_c576'/f'{o}.npy',OLD/'runs/forecasts/lightgbm_raw_c576'/f'{o}.json']]
    write(R/'runs/confirmation_binding.json',dict(frozen_sha256=c.sha(R/'runs/frozen.json'),global_frozen_sha256=c.sha(global_path),input_sha256={path.relative_to(P).as_posix():c.sha(path) for path in inputs}))
    pred={o:predict(o) for o in c.ALL+[1728]};recipe=p['proposal'];folder=R/'runs/final'/recipe['name'];folder.mkdir(parents=True,exist_ok=True)
    for o,v in pred.items():np.save(folder/f'{o}.npy',v)
    sys.path.insert(0,str(P/'foundation_gate_20261018'));from predict_frozen import write_official
    data=c.Data();csv=folder/'candidate_official.csv';write_official(csv,pred[1728],data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist(),data.columns)
    reports={ref:{group:old.report(pred,origins,base) for group,origins in [('development',c.DEV),('confirmation',c.CONF),('all',c.ALL)]} for ref,base in [('target',c.BASE),('published',old.G)]}
    for ref in reports:assert abs(reports[ref]['development']['mean_gain_percent']-recipe[ref]['mean_gain_percent'])<1e-9
    qualified=all(reports[ref]['all']['eligible'] for ref in reports)
    row=dict(name=recipe['name'],recipe=recipe,**reports,qualifies_upgrade=qualified,one_percent_met=bool(qualified and reports['target']['all']['mean_gain_percent']>=1),predictions={str(o):dict(path=(folder/f'{o}.npy').relative_to(P).as_posix(),sha256=c.sha(folder/f'{o}.npy')) for o in c.ALL+[1728]},official_csv=dict(path=csv.relative_to(P).as_posix(),sha256=c.sha(csv),shape=[289,218]))
    write(R/'runs/confirmation.json',dict(frozen_sha256=c.sha(R/'runs/frozen.json'),candidates=[row],historical_exploratory=True,independent_blind_validation=False,additional_tuning=False));print('FIXED_PROPOSAL_CONFIRM',qualified,row['published']['all']['mean_gain_percent'])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['register','confirm']);args=parser.parse_args();globals()[args.mode]()
