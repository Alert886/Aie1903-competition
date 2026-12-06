import argparse
from pathlib import Path
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from .core import Data,DEFAULT_DATA,DEV,HORIZON,Budget,metrics,seasonal,write_json,read_json
from .model import Config

def main():
    p=argparse.ArgumentParser(description='Scratch LSTM: fit, backtest, frozen prediction, cost comparison')
    p.add_argument('--data-dir',type=Path,default=DEFAULT_DATA)
    p.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train'); t.add_argument('--config',type=Path); t.add_argument('--origin',type=int,choices=DEV,default=864)
    t.add_argument('--out',type=Path,required=True); t.add_argument('--epochs',type=int,default=25)
    t.add_argument('--reference-dir',type=Path); t.add_argument('--max-batches',type=int); t.add_argument('--resume',action='store_true')
    t.add_argument('--budget',type=Path,default=Path('runs/main/budget.json'))
    bt=sub.add_parser('backtest'); bt.add_argument('--out',type=Path,required=True)
    for name in ['search','stability','freeze','finalize','baselines']:
        s=sub.add_parser(name); s.add_argument('--out',type=Path,required=True); s.add_argument('--reference-dir',type=Path,required=True)
    pr=sub.add_parser('predict'); pr.add_argument('--checkpoint',type=Path,required=True); pr.add_argument('--origin',type=int,required=True); pr.add_argument('--out',type=Path,required=True)
    b=sub.add_parser('benchmark'); b.add_argument('--checkpoints',type=Path,nargs='+',required=True); b.add_argument('--out',type=Path,required=True)
    e=sub.add_parser('external'); e.add_argument('--out',type=Path,required=True); e.add_argument('--chronos-path',type=Path,required=True); e.add_argument('--timesfm-path',type=Path,required=True); e.add_argument('--budget',type=Path,required=True)
    r=sub.add_parser('report'); r.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); data=Data(a.data_dir)
    if a.command=='backtest':
        rows=[]
        for origin in DEV:
            for method in ['naive','geometric']:
                pred=seasonal(data.values,origin,method)
                rows.append({'origin':origin,'method':method,'scores':metrics(data.values[origin:origin+HORIZON],pred)})
        write_json(a.out,{'data':data.fingerprint,'records':rows}); return
    import torch
    if a.command=='report':
        from .report import build
        build(a.out); return
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; no silent CPU fallback')
    from . import engine,experiment
    if a.command=='train':
        cfg=Config(**read_json(a.config)) if a.config else Config()
        ref=experiment.external_reference(data,a.reference_dir,a.origin) if a.reference_dir else None
        with Budget(a.budget,'verify' if a.max_batches else 'baseline') as budget:
            engine.train(data,cfg,a.origin,a.out,a.device,a.epochs,reference=ref,resume=a.resume,budget=budget,max_batches=a.max_batches)
    elif a.command=='predict':
        import numpy as np
        if a.out.exists(): raise FileExistsError(a.out)
        pred=engine.checkpoint_prediction(data,a.checkpoint,a.origin,a.device)
        a.out.parent.mkdir(parents=True,exist_ok=True); np.save(a.out,pred)
    elif a.command=='benchmark':
        experiment.benchmark(data,a.checkpoints,a.device,a.out)
    elif a.command=='external':
        from .external import build_reference
        build_reference(data,a.out,a.chronos_path,a.timesfm_path,a.device,a.budget)
    elif a.command=='freeze': experiment.freeze(data,a.out,a.reference_dir)
    elif a.command=='search': experiment.search(data,a.out,a.reference_dir,a.device)
    elif a.command=='baselines': experiment.baselines(data,a.out,a.reference_dir,a.device)
    elif a.command=='stability': experiment.stability(data,a.out,a.reference_dir,a.device)
    elif a.command=='finalize': experiment.final_stage(data,a.out,a.reference_dir,a.device)

if __name__=='__main__': main()
