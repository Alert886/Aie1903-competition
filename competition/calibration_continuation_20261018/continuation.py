"""Finite fixed-formula iteration control; no coefficient fitting or new model training."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
R=Path(__file__).resolve().parent;P=R.parent
sys.path.insert(0,str(P/'distribution_shape_20261018'));import experiment as e
G=P/'temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none'
REPLAY=P/'temporal_round_20261018/replay_manifest.json'
STEPS=[2,3]  # Total applications including the already published first application.

def write(p,v):e.write(p,v)
def sha(p):return e.sha(p)
def read(p):return e.read(p)

def register():
    m=read(REPLAY);assert m['candidate']=='distribution_balanced_exclude_none'
    files=[Path(__file__),REPLAY,P/'temporal_round_20261018/round_summary.json',
        P/'temporal_round_20261018/predict_frozen.py',P/'distribution_shape_20261018/experiment.py',e.TRAIN]
    files.extend(folder/f'{o}.npy' for folder in [G,e.B] for o in e.DEV)
    write(R/'protocol.json',dict(created_unix=time.time(),development=e.DEV,confirmation=e.CONF,total_steps=STEPS,
        current_reference=G.relative_to(P).as_posix(),fixed_target=e.B.relative_to(P).as_posix(),
        source_sha256={p.relative_to(P).as_posix():sha(p) for p in files},
        mechanism='Apply the already retained bounded distribution-shape formula again to its own prediction. Same historical prefix, directions and exact coefficients, no refitting. Total2or3applications only. This is a strength/iteration control, not a new model.',
        motivation='Previous retained formula gave5meanwins on6historicalwindows. Test whether that fixed direction has remaining useful amplitude. It may overcorrect; do not extrapolate its earlier gain.',
        selection='Evaluate only2DEVcandidates. Both current and fixedtarget require>=4strictmetricmeans,overallmeanlower,majorityDEVwindowsbetter,everyfoldmetricratio<=1.02+1e-8. Prefer5currentmeanwins,thenfixedtargetmean,thensmalleriterationcount. Freeze atmost1;noadditionaliterations,coefficientoptimizationorCONFbasedselection.',
        confirmation_procedure='If emptyfreeze stop. Otherwise wait for parentexplicitrelease boundtoallroundfreezes,then onefixed evaluation at576,1152,1439 and1728. No tuning.',
        formula=dict(directions=m['directions'],coefficients=m['coefficients']),
        exploratory_historical=True,independent_blind_test=False,no_new_GPU=True,no_official_submission=True))
    print('REGISTERED',sha(R/'protocol.json'))

def guard():
    p=read(R/'protocol.json')
    for name,h in p['source_sha256'].items():assert sha(P/name)==h,name
    return p

def step(a,o,g,formula):
    dd=[]
    for name in formula['directions']:
        cfg=next(c for c in e.CONFIGS if c['name']==name);dd.append(e.delta_for(a,o,g,cfg))
    d=np.stack(dd+[g],-1)/1e6
    result=(g/1e6+d@np.array(formula['coefficients']))*1e6
    assert result.shape==(289,217) and np.isfinite(result).all() and (result>=0).all()
    return result

def reports(pred,origins):
    a=e.values();truth=[a[o:o+289] for o in origins]
    return {key:e.score(truth,[pred[o] for o in origins],[e.load_ref(folder,o) for o in origins])
        for key,folder in [('current',G),('target',e.B)]}

def develop():
    protocol=guard();a=e.values();cache={s:{} for s in STEPS};cases=[]
    for o in e.DEV:
        pred=e.load_ref(G,o);mutated=a.copy();mutated[o:]=1e12;other=pred.copy()
        for s in STEPS:
            pred=step(a,o,pred,protocol['formula']);other=step(mutated,o,other,protocol['formula'])
            assert np.array_equal(pred,other)
            cache[s][o]=pred;cases.append(dict(origin=o,total_steps=s,future_mutation_max_abs=0))
    rows=[]
    for s,pred in cache.items():
        rr=reports(pred,e.DEV);files={}
        for o,value in pred.items():
            path=R/f'runs/development/steps{s}/{o}.npy';assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True);np.save(path,value)
            files[str(o)]=dict(path=path.relative_to(P).as_posix(),sha256=sha(path))
        row=dict(total_steps=s,**rr,eligible=all(v['eligible'] for v in rr.values()),predictions=files)
        rows.append(row);print('DEVELOPMENT',s,rr['current']['mean_gain_percent'],rr['current']['metric_wins'],row['eligible'])
    selected=sorted([v for v in rows if v['eligible']],key=lambda v:(v['current']['metric_wins']!=5,-v['target']['mean_gain_percent'],v['total_steps']))[:1]
    write(R/'development.json',dict(rows=rows,checks=cases,protocol_sha256=sha(R/'protocol.json'),CONF_read=False))
    write(R/'frozen.json',dict(selected=selected,protocol_sha256=sha(R/'protocol.json'),development_sha256=sha(R/'development.json'),CONF_read=False))
    print('FROZEN',[v['total_steps'] for v in selected],sha(R/'frozen.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','develop']);args=p.parse_args();globals()[args.mode]()
