"""Frozen-output reproduction; no model, checkpoint or prediction selection."""
import argparse,dataclasses,json,sys
import numpy as np
import torch
import flatness as f
import evaluate as e

a=f.a


def main(device):
    f.validate();a.runtime();data=a.Data();rows=a.read_json(f.ROOT/'runs/all_dev_results.json');frozen=a.read_json(f.ROOT/'runs/frozen.json')
    assert frozen['sources']==f.stamp() and len(rows)==40
    checks=[];comparisons=[];ledger=f.Ledger() if device=='cuda' else None
    if ledger:ledger.__enter__()
    try:
        for origin in f.DEV:
            changed=a.Data();changed.values[origin:]*=19
            bank=a.Bank(data,origin,f.configurations()[0],device,training=False)
            other=a.Bank(changed,origin,f.configurations()[0],device,training=False)
            for cfg in f.configurations():
                folder=f.folder(cfg,origin);meta=a.read_json(folder/'complete.json');assert meta['identity']['sources']==f.stamp()
                for step in f.STEPS:
                    for readout in ['raw'] if cfg.diagnostic_only else f.READOUTS:
                        if ledger:ledger.check()
                        stem=folder/f'{readout}_{step:04}'
                        cp=torch.load(str(stem)+'.pt',map_location=device,weights_only=True)
                        assert cp['identity']==meta['identity'] and cp['macro_step']==step and cp['readout']==readout
                        assert cp['optimizer_updates']==step*(2 if cfg.diagnostic_only else 1)
                        assert cp['forward_backward_passes']==step*(2 if cfg.diagnostic_only or cfg.optimizer_kind.startswith('sam') else 1)
                        if not cfg.diagnostic_only:assert cp['ema_count']==step-49 and cp['swa_count']==(step-50)//10+1
                        model=a.Model(cfg).to(device);model.load_state_dict(cp['state_dict']);pred=a.infer(model,bank)
                        saved=np.load(str(stem)+'.npy');delta=float(np.max(np.abs(pred-saved)))
                        if device=='cuda':np.testing.assert_array_equal(pred,saved)
                        np.testing.assert_array_equal(pred,a.infer(model,other))
                        checks.append({'config':cfg.name,'origin':origin,'steps':step,'readout':readout,
                            'max_abs_reload_error':delta,'prefix_prediction_identical':True,
                            'weight_sha256':a.sha(str(stem)+'.pt'),'prediction_sha256':a.sha(str(stem)+'.npy')})
        for row in rows:
            cfg=f.Config(**row['config']);step=row['steps'];readout=row['readout']
            for name,h in row['input_hashes'].items():assert a.sha(f.ROOT/name)==h
            def scores(config,kind):return np.stack([e.vec(data.values[o:o+289],e.load(config,o,kind,step)[0]) for o in f.DEV])
            pred=scores(cfg,readout);refs={key:np.stack([e.vec(data.values[o:o+289],np.load(f.PROJECT/path/f'{o}.npy')) for o in f.DEV]) for key,path in e.REFS.items()}
            control=next(c for c in f.configurations() if c.head==cfg.head and c.optimizer_kind=='adamw')
            twice=next(c for c in f.configurations() if c.head==cfg.head and c.optimizer_kind=='adamw2x')
            refs.update(matched_same_updates=scores(control,'raw'),adamw_two_pass_diagnostic=scores(twice,'raw'),same_trajectory_raw=scores(cfg,'raw'))
            for name,ref in refs.items():
                ratio=pred/ref;record=row['comparisons'][name];np.testing.assert_array_equal(ratio,record['ratios'])
                assert record['improved_metrics']==int((ratio.mean(0)<1-1e-8).sum())
                assert record['winning_windows']==int((ratio.mean(1)<1-1e-8).sum())
                assert record['mean_ratio']==float(ratio.mean());comparisons.append({'id':row['id'],'reference':name})
        eligible=[]
        for row in rows:
            r=np.array(row['comparisons']['bestpure']['ratios'])
            if not row['diagnostic_only'] and r.mean()<1-1e-8 and (r.mean(0)<1-1e-8).sum()>=4 and (r.mean(1)<1-1e-8).sum()>=2 and r.max()<=1.02+1e-8:eligible.append(row)
        ranked=sorted(eligible,key=lambda r:(r['comparisons']['bestpure']['improved_metrics']!=5,r['comparisons']['bestpure']['mean_ratio'],r['comparisons']['bestpure']['worst_metric_regression_percent'],r['steps'],r['id']))
        assert frozen['ranking']==[r['id'] for r in ranked]
        assert all(not r['diagnostic_only'] and r in ranked for r in frozen['candidates'])
        report={'sources':f.stamp(),'audit_source_sha256':a.sha(__file__),'device':device,'prediction_count':len(checks),
            'checks':checks,'canonical_comparisons':comparisons,'eligible_count':len(eligible),'diagnostic_controls_excluded':True,
            'frozen_sha256':a.sha(f.ROOT/'runs/frozen.json'),'confirmation_evaluated':False}
        a.write_json(f.ROOT/f'runs/audit_{device}.json',report)
        print(json.dumps({'predictions':len(checks),'comparisons':len(comparisons),'eligible':len(eligible),'max_abs_reload_error':max(c['max_abs_reload_error'] for c in checks)}),flush=True)
    finally:
        if ledger:ledger.__exit__(*sys.exc_info())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=p.parse_args();main(args.device)
