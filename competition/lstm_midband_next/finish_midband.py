"""Frozen recipes, independent seeds, exported predictions; no CONF reselection."""
import argparse,importlib.metadata,platform
import numpy as np
import pandas as pd
import torch
from midband import *
from evaluate_midband import DEV,CONF,KEYS,frozen,assess,prediction_path

def train_fixed(row,origins,seeds):
    for seed in seeds:
        cfg=Config(**row['config']);cfg.seed=seed
        for o in origins:
            p=prediction_path(row,o,seed)
            if p.exists():
                identity=read_json(p.parent/'complete.json')['identity']
                assert identity['source']==source_hash() and identity['data']==Data().fingerprint
                continue
            train(cfg,o,(row['steps'],))

def confirmation_training():
    for row in frozen()['selected']:train_fixed(row,CONF,[42])

def seed42_delivery():
    f=frozen()
    for row in f['selected']:train_fixed(row,[1728],[42])
    for candidate in f['ranked_candidates']:
        preds={o:sum(w*np.load(prediction_path(r,o,42)) for w,r in zip(candidate['recipe_weights'],f['selected'])) for o in DEV+CONF+[1728]}
        export(preds,ROOT/f'runs/final/{candidate["id"]}/42')
        for o in DEV:np.testing.assert_array_equal(preds[o],np.load(ROOT/candidate['development_paths'][str(o)]))
    print('Frozen seed42 candidates exported at final/{id}/42 for all seven origins; no metrics displayed.',flush=True)

def control_row(row):
    r=dict(row);cfg=dict(row['config']);cfg.update(name=f'{cfg["head"]}_control',loss_recipe='control',mid_weight=0.,bias_weight=0.)
    r.update(config=cfg,name=f'{cfg["name"]}@{row["steps"]}');return r

def paired_report(new,control,origins):
    data=Data();rows=[]
    for o in origins:
        a=metrics(data.values[o:o+289],new[o]);b=metrics(data.values[o:o+289],control[o])
        ratio={k:a[k]/b[k] for k in KEYS}
        rows.append({'origin':o,'new_scores':a,'control_scores':b,'ratios':ratio,'mean_ratio':float(np.mean(list(ratio.values()))),
            'wins':sum(v<1 for v in ratio.values())})
    matrix=np.array([list(r['ratios'].values()) for r in rows])
    return {'folds':rows,'mean_ratio':float(matrix.mean()),'metric_mean_ratios':dict(zip(KEYS,matrix.mean(0).tolist())),
        'five_mean_improved':bool((matrix.mean(0)<1).all()),'improved_folds':int((matrix.mean(1)<1).sum()),'worst_ratio':float(matrix.max())}

def matched_controls():
    f=frozen();paired=[];controls=[control_row(r) for r in f['selected']];families=[]
    for ri,(row,control) in enumerate(zip(f['selected'],controls)):
        train_fixed(control,DEV+CONF+[1728],[42,1903,2026]);members=[];new_members=[]
        for seed in [42,1903,2026]:
            p={o:np.load(prediction_path(control,o,seed)) for o in DEV+CONF+[1728]}
            new={o:np.load(prediction_path(row,o,seed)) for o in DEV+CONF+[1728]}
            paired.append({'member':ri,'seed':seed,'new_recipe':row['name'],'control_recipe':control['name'],**paired_report(new,p,DEV+CONF)})
            export(p,ROOT/f'runs/matched_control/member{ri}/{seed}');members.append(p);new_members.append(new)
        mean={o:np.mean([p[o] for p in members],0) for o in DEV+CONF+[1728]}
        new_mean={o:np.mean([p[o] for p in new_members],0) for o in DEV+CONF+[1728]}
        export(mean,ROOT/f'runs/matched_control/member{ri}/equal_average');families.append(members)
        paired.append({'member':ri,'seed':'equal_average','new_recipe':row['name'],'control_recipe':control['name'],**paired_report(new_mean,mean,DEV+CONF)})
    combinations=[]
    for si,seed in enumerate([42,1903,2026]):
        p={o:sum(w*family[si][o] for w,family in zip(f['ensemble']['weights'],families)) for o in DEV+CONF+[1728]}
        new={o:np.load(ROOT/f'runs/final/ensemble/{seed}/{o}.npy') for o in DEV+CONF+[1728]}
        paired.append({'member':'ensemble','seed':seed,**paired_report(new,p,DEV+CONF)})
        export(p,ROOT/f'runs/matched_control/ensemble/{seed}');combinations.append(p)
    mean={o:np.mean([p[o] for p in combinations],0) for o in DEV+CONF+[1728]}
    new={o:np.load(ROOT/f'runs/final/ensemble/equal_average/{o}.npy') for o in DEV+CONF+[1728]}
    export(mean,ROOT/'runs/matched_control/ensemble/equal_average')
    paired.append({'member':'ensemble','seed':'equal_average',**paired_report(new,mean,DEV+CONF)})
    write_json(ROOT/'runs/matched_controls.json',{'protocol_sha256':sha(ROOT/'matched_control_protocol.json'),'results':paired,
        'selection_changed':False,'interpretation':'Paired attribution diagnostics, not a second selection loop; same seed does not establish bitwise deterministic training.'})
    print('Matched controls trained and compared; frozen choice unchanged.',flush=True)

def stability():
    f=frozen()
    # All three head families and weights were selected on DEV, before CONF.
    for row in f['selected']:train_fixed(row,DEV+CONF+[1728],[42,1903,2026])
    rows=[];family_means=[]
    for ri,row in enumerate(f['selected']):
        members=[]
        for seed in [42,1903,2026]:
            preds={o:np.load(prediction_path(row,o,seed)) for o in DEV+CONF+[1728]}
            rows.append({'member':ri,'name':row['name'],'seed':seed,**assess(preds,DEV+CONF)})
            members.append(preds)
        mean={o:np.mean([p[o] for p in members],0) for o in DEV+CONF+[1728]};family_means.append(mean)
        rows.append({'member':ri,'name':row['name'],'seed':'equal_average',**assess(mean,DEV+CONF)})
        for seed,p in list(zip([42,1903,2026],members))+[('equal_average',mean)]:export(p,ROOT/f'runs/final/member{ri}/{seed}')
    seed_ensembles=[]
    for seed in [42,1903,2026]:
        pred={o:sum(w*np.load(prediction_path(r,o,seed)) for w,r in zip(f['ensemble']['weights'],f['selected'])) for o in DEV+CONF+[1728]}
        rows.append({'member':'ensemble','name':'frozen_structure_ensemble','seed':seed,**assess(pred,DEV+CONF)})
        export(pred,ROOT/f'runs/final/ensemble/{seed}');seed_ensembles.append(pred)
    combined={o:np.mean([p[o] for p in seed_ensembles],0) for o in DEV+CONF+[1728]}
    rows.append({'member':'ensemble','name':'frozen_structure_ensemble','seed':'equal_average',**assess(combined,DEV+CONF)})
    export(combined,ROOT/'runs/final/ensemble/equal_average');write_json(ROOT/'runs/stability.json',rows)
    print('Stability completed for three frozen families and the fixed structure ensemble.',flush=True)

def export(preds,out):
    data=Data();out.mkdir(parents=True,exist_ok=True)
    for o,p in preds.items():
        assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
        np.save(out/f'{o}.npy',p)
    frame=pd.DataFrame(preds[1728],columns=data.columns)
    frame.insert(0,'timestamp',data.timestamps[1728:].astype(str));frame.to_csv(out/'candidate.csv',index=False)

def verify_reload():
    runtime();checks=[]
    recipes=list(enumerate(frozen()['selected']))+[(f'control{i}',control_row(r)) for i,r in enumerate(frozen()['selected'])]
    seen=set()
    with Ledger():
        for ri,row in recipes:
            for seed in [42,1903,2026]:
                for o in DEV+CONF+[1728]:
                    path=prediction_path(row,o,seed).with_name(f'step{row["steps"]:04}.pt')
                    if str(path) in seen:continue
                    seen.add(str(path))
                    model,bank=load(path,o);pred=infer(model,bank);expected=np.load(prediction_path(row,o,seed))
                    np.testing.assert_allclose(pred,expected,rtol=2e-6,atol=.1)
                    changed=Data();changed.values[o:]*=101
                    other=Bank(changed,o,model.cfg,'cuda',training=False)
                    np.testing.assert_array_equal(pred,infer(model,other))
                    checks.append({'member':ri,'seed':seed,'origin':o,'maximum_absolute_difference':float(abs(pred-expected).max()),
                        'prefix_prediction_invariance':True,'checkpoint_sha256':sha(path)})
    write_json(ROOT/'runs/reload.json',{'checks':checks,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),
        'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_tf32':torch.backends.cudnn.allow_tf32,'matmul_tf32':torch.backends.cuda.matmul.allow_tf32})
    write_json(ROOT/'environment.json',{'python':platform.python_version(),'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}})
    print('All',len(checks),'primary and matched-control checkpoints reloaded and prefix-tested; no timing benchmark.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['confirmation_training','seed42_delivery','stability','matched_controls','verify_reload']);a=p.parse_args();globals()[a.mode]()
