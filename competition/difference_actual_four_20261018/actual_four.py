"""Fixed DEV proposal under actual four-metric acceptance; no optimization here."""
from pathlib import Path
import sys,json,time,argparse
sys.dont_write_bytecode=True
import numpy as np
R=Path(__file__).resolve().parent;P=R.parent
sys.path.insert(0,str(P/'foundation_difference_20261018'))
import fit as old
c=old.c;read=old.read;write=old.write

def bound_files():
    return [R/'actual_four.py',R/'infer.py',P/'foundation_difference_20261018/protocol.json',P/'foundation_difference_20261018/source_registration.json',P/'foundation_difference_20261018/runs/development.json',P/'foundation_difference_20261018/runs/frozen.json',P/'foundation_difference_20261018/runs/independent_audit.json',P/'foundation_difference_20261018/runtime.py',P/'foundation_difference_20261018/fit.py',P/'branch_transfer_20261018/branch.py',P/'innovation_20261018/common.py',P/'lstm_scratch/lstm_lab/core.py']

def register():
    assert not (R/'protocol.json').exists();old.frozen()
    assert read(P/'foundation_difference_20261018/runs/independent_audit.json')['passed']
    dev=read(P/'foundation_difference_20261018/runs/development.json');proposals=[]
    for row in dev['candidates']:
        alpha,cal=row['coefficients'];upper=1 if row['structure'].endswith('component_replace') else .6
        feasible=0<=alpha<=upper and -.005<=cal<=.005 and (not row['structure'].endswith('component_replace') or alpha<=1+cal)
        if feasible and row['target']['eligible'] and row['published']['eligible']:
            pred={o:old.predict(row,o) for o in c.DEV}
            for reference,base in [('target',c.BASE),('published',old.G)]:
                report=old.report(pred,c.DEV,base);assert report['eligible']
                assert abs(report['mean_gain_percent']-row[reference]['mean_gain_percent'])<1e-9
            proposals.append(row)
    proposals.sort(key=lambda r:(r['published']['metric_wins']!=5,-round(r['target']['mean_gain_percent'],7),sum(x*x for x in r['coefficients']),r['name']))
    assert len(proposals)==1,'Known finite DEV proposal must not expand silently'
    row=dict(proposals[0],eligible_for_freeze=True,original_solver_eligible_for_freeze=False,selection_basis='Fixed bounded prediction proposal; actual four metrics, not solver convergence or .01% per-metric margin')
    protocol=dict(created_unix=time.time(),data=c.Data().fingerprint,development=c.DEV,confirmation=c.CONF,final=1728,
        source_experiment='foundation_difference_20261018',proposal=row,
        disclosure='After seeing only new DEV results, preserve a finite coefficient proposal satisfying the user actual-four criterion. Original SLSQP failed convergence and .9999 protected margin. This is not a converged optimizer solution and no optimality claim is made. Original strict experiment stays empty/frozen.',
        acceptance='At least four mean metric ratios <1-1e-8, overall ratio<1-1e-8, majority windows better, max foldmetric<=1.02+1e-8 against both target and previous published. No minimum .01% gain per protected metric. Coefficient bounds/nonnegativity still verified.',
        no_new_fits=True,no_new_quantile_or_weight_search=True,frozen_coefficient_recipe=True,
        no_new_confirmation_read=True,historical_exploratory=True,independent_blind_validation=False,
        inference='Reuse pinned Toto1B and identical prefix logratio_c288 inputs/native median; same causal reconstruction. Only this one expert at CONF and1728. Save into this new directory. CUDA reload/future mutation exact.',
        checkpoint=old.read(old.ROOT/'protocol.json')['checkpoint'],sources={p.relative_to(P).as_posix():c.sha(p) for p in bound_files()},
        inputs={p.relative_to(P).as_posix():c.sha(p) for o in c.DEV for p in [old.G/f'{o}.npy',c.BASE/f'{o}.npy',old.ROOT/'runs/forecasts/logratio_c288'/f'{o}.npy',old.ROOT/'runs/forecasts/logratio_c288'/f'{o}.json']})
    write(R/'protocol.json',protocol)
    write(R/'runs/frozen.json',dict(created_unix=time.time(),protocol_sha256=c.sha(R/'protocol.json'),selected=[row],actual_four_only=True,no_new_confirmation_read=True))
    print('ACTUAL_FOUR_FROZEN',row['name'],row['published']['mean_gain_percent'],c.sha(R/'protocol.json'))

def guard():
    p=read(R/'protocol.json');f=read(R/'runs/frozen.json');assert f['protocol_sha256']==c.sha(R/'protocol.json') and p['data']==c.Data().fingerprint
    for key in ['sources','inputs']:
        for name,digest in p[key].items():assert c.sha(P/name)==digest,name
    assert f['selected']==[p['proposal']];return p,f

def predict(o):
    p,_=guard();recipe=p['proposal']
    if o in c.DEV:return old.predict(recipe,o)
    path=R/'runs/forecasts'/f'{o}.npy';meta=read(path.with_suffix('.json'));assert meta['sha256']==c.sha(path) and meta['protocol_sha256']==c.sha(R/'protocol.json')
    q=np.load(path,allow_pickle=False);g=old.shared.array(old.G,o);alpha,cal=recipe['coefficients']
    assert recipe['structure']=='logratio_c288__independent'
    result=(1+cal)*g+alpha*g/(g+1e6)*(q-g);assert np.isfinite(result).all() and (result>=0).all();return result

def confirm():
    p,f=guard();assert not (R/'runs/confirmation.json').exists();assert read(R/'runs/model_verification.json')['passed']
    global_frozen=read(P/'structure_round_20261018/global_frozen.json')
    assert any(r['folder']==R.name and r['name']==p['proposal']['name'] for r in global_frozen['ordered_candidates'])
    inputs={path.relative_to(P).as_posix():c.sha(path) for o in c.ALL+[1728] for path in [old.G/f'{o}.npy',c.BASE/f'{o}.npy']}
    inputs.update({path.relative_to(P).as_posix():c.sha(path) for o in c.CONF+[1728] for path in [R/'runs/forecasts'/f'{o}.npy',R/'runs/forecasts'/f'{o}.json']})
    write(R/'runs/confirmation_binding.json',dict(frozen_sha256=c.sha(R/'runs/frozen.json'),global_frozen_sha256=c.sha(P/'structure_round_20261018/global_frozen.json'),input_sha256=inputs))
    pred={o:predict(o) for o in c.ALL+[1728]};recipe=p['proposal'];folder=R/'runs/final'/recipe['name'];folder.mkdir(parents=True,exist_ok=True)
    for o,v in pred.items():np.save(folder/f'{o}.npy',v)
    sys.path.insert(0,str(P/'foundation_gate_20261018'));from predict_frozen import write_official
    data=c.Data();csv=folder/'candidate_official.csv';write_official(csv,pred[1728],data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist(),data.columns)
    reports={ref:{group:old.report(pred,origins,base) for group,origins in [('development',c.DEV),('confirmation',c.CONF),('all',c.ALL)]} for ref,base in [('target',c.BASE),('published',old.G)]}
    for ref in reports:assert abs(reports[ref]['development']['mean_gain_percent']-recipe[ref]['mean_gain_percent'])<1e-9
    qualified=all(reports[ref]['all']['eligible'] for ref in reports)
    row=dict(name=recipe['name'],recipe=recipe,**reports,qualifies_upgrade=qualified,one_percent_met=bool(qualified and reports['target']['all']['mean_gain_percent']>=1),
        predictions={str(o):dict(path=(folder/f'{o}.npy').relative_to(P).as_posix(),sha256=c.sha(folder/f'{o}.npy')) for o in c.ALL+[1728]},official_csv=dict(path=csv.relative_to(P).as_posix(),sha256=c.sha(csv),shape=[289,218]))
    write(R/'runs/confirmation.json',dict(frozen_sha256=c.sha(R/'runs/frozen.json'),candidates=[row],historical_exploratory=True,independent_blind_validation=False,additional_tuning=False))
    print('ACTUAL_FOUR_CONFIRM',row['target']['all']['mean_gain_percent'],row['published']['all']['mean_gain_percent'],row['published']['all']['metric_wins'],qualified)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['register','confirm']);args=a.parse_args();globals()[args.mode]()
