"""Post-selection reproduction only; cannot select a new model or alter outputs."""
import argparse, dataclasses, hashlib, json, sys
import numpy as np
import torch
import mixup as m
import evaluate as e

a=m.a


def main(device):
    m.validate();a.runtime();data=a.Data()
    rows=a.read_json(m.ROOT/'runs/all_dev_results.json')
    frozen=a.read_json(m.ROOT/'runs/frozen.json')
    assert frozen['sources']==m.stamp() and len(rows)==36
    checks=[];comparisons=[];eligibles=[]
    ledger=m.Ledger() if device=='cuda' else None
    if ledger:ledger.__enter__()
    try:
        for origin in m.DEV:
            changed=a.Data();changed.values[origin:]*=19
            # Every head/recipe has identical real-panel preprocessing.
            cfg=m.configurations()[0]
            bank=a.Bank(data,origin,cfg,device,training=False)
            other=a.Bank(changed,origin,cfg,device,training=False)
            for key,value in bank.batch(predict=True).items():
                torch.testing.assert_close(value,other.batch(predict=True)[key],rtol=0,atol=0)
            np.testing.assert_array_equal(a.seasonal(data.values,origin)[0],a.seasonal(data.values,origin)[288])
            for cfg in m.configurations():
                folder=m.folder(cfg,origin);meta=a.read_json(folder/'complete.json')
                assert meta['identity']['sources']==m.stamp()
                assert meta['identity']['config']==dataclasses.asdict(cfg)
                control=dataclasses.replace(cfg,recipe='none',name=f'{cfg.head}_none')
                control_meta=a.read_json(m.folder(control,origin)/'complete.json')
                for key in ['initial_state_sha256','sampler_sha256']:
                    assert meta['identity'][key]==control_meta['identity'][key]
                for step in m.STEPS:
                    if ledger:ledger.check()
                    cp=torch.load(folder/f'step{step:04}.pt',map_location=device,weights_only=True)
                    assert cp['identity']==meta['identity'] and cp['step']==step
                    model=m.Model(cfg).to(device);model.load_state_dict(cp['state_dict'])
                    saved=np.load(folder/f'prediction{step:04}.npy')
                    reproduced=m.infer(model,bank)
                    delta=float(np.max(np.abs(saved-reproduced)))
                    if device=='cuda':np.testing.assert_array_equal(saved,reproduced)
                    np.testing.assert_array_equal(reproduced,m.infer(model,other))
                    checks.append({'config':cfg.name,'origin':origin,'step':step,
                        'max_abs_reload_error':delta,'future_modified_prediction_identical':True,
                        'weight_sha256':a.sha(folder/f'step{step:04}.pt'),
                        'prediction_sha256':a.sha(folder/f'prediction{step:04}.npy')})
        for row in rows:
            cfg=m.Config(**row['config']);step=row['steps'];control=dataclasses.replace(cfg,recipe='none',name=f'{cfg.head}_none')
            for name,h in row['input_hashes'].items():assert a.sha(m.ROOT/name)==h
            scores=np.stack([e.vec(data.values[o:o+289],np.load(m.folder(cfg,o)/f'prediction{step:04}.npy')) for o in m.DEV])
            refs={key:np.stack([e.vec(data.values[o:o+289],np.load(m.PROJECT/path/f'{o}.npy')) for o in m.DEV]) for key,path in e.REFS.items()}
            refs['matched_none']=np.stack([e.vec(data.values[o:o+289],np.load(m.folder(control,o)/f'prediction{step:04}.npy')) for o in m.DEV])
            for name,reference in refs.items():
                ratio=scores/reference;record=row['comparisons'][name]
                np.testing.assert_array_equal(ratio,record['ratios'])
                assert record['improved_metrics']==int((ratio.mean(0)<1-1e-8).sum())
                assert record['winning_windows']==int((ratio.mean(1)<1-1e-8).sum())
                assert record['mean_ratio']==float(ratio.mean())
                comparisons.append({'id':row['id'],'reference':name,'reproduced_exact':True})
            ratio=scores/refs['bestpure']
            if ratio.mean()<1-1e-8 and (ratio.mean(0)<1-1e-8).sum()>=4 and (ratio.mean(1)<1-1e-8).sum()>=2 and ratio.max()<=1.02+1e-8:
                eligibles.append(row)
        ranked=sorted(eligibles,key=lambda row:(row['comparisons']['bestpure']['improved_metrics']!=5,
            row['comparisons']['bestpure']['mean_ratio'],row['comparisons']['bestpure']['worst_metric_regression_percent'],row['steps'],row['id']))
        assert frozen['ranking']==[row['id'] for row in ranked]
        assert all(row in ranked for row in frozen['candidates']) and len(frozen['candidates'])<=2
        report={'sources':m.stamp(),'auditor_sha256':a.sha(__file__),'device':device,
            'frozen_sha256':a.sha(m.ROOT/'runs/frozen.json'),'checks':checks,
            'prediction_count':len(checks),'canonical_comparisons':comparisons,
            'same_initialization_and_sampler_across_recipes':True,'step289_past_only':True,
            'eligible_count':len(ranked),'confirmation_evaluated':False}
        a.write_json(m.ROOT/f'runs/audit_{device}.json',report)
        print(json.dumps({'reloaded':len(checks),'comparisons':len(comparisons),'eligible':len(ranked),
            'max_abs_reload_error':max(c['max_abs_reload_error'] for c in checks)}),flush=True)
    finally:
        if ledger:ledger.__exit__(*sys.exc_info())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=p.parse_args();main(args.device)
