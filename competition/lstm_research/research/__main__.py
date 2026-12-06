import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
from pathlib import Path
from .common import Data,ROOT,BUDGET,Budget,read_json,write_json

def main():
    parser=argparse.ArgumentParser(description='Scratch recurrent research extension')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ['register','search','stability','freeze','finalize','report','smoke','profile','benchmark']:
        p=sub.add_parser(name); p.add_argument('--out',type=Path,default=ROOT/'runs/main')
    for name in ['train','backtest']:
        p=sub.add_parser(name); p.add_argument('--config',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
        p.add_argument('--epochs',type=int,default=15); p.add_argument('--origin',type=int,choices=[720,864,1008],default=864)
    p=sub.add_parser('predict'); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); data=Data()
    from . import experiment
    if args.command=='register': experiment.register(data,args.out)
    elif args.command=='report':
        from .report import build
        build(data,args.out)
    elif args.command=='freeze': experiment.freeze(data,args.out)
    else:
        import torch
        if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        if args.command=='search': experiment.search(data,args.out,args.device)
        elif args.command=='stability': experiment.stability(data,args.out,args.device)
        elif args.command=='finalize': experiment.final(data,args.out,args.device)
        elif args.command=='benchmark': experiment.benchmark(data,args.out,args.device)
        elif args.command in ['profile','smoke']:
            from .performance import profile,smoke
            if args.device!='cuda': raise ValueError('GPU validation requires CUDA')
            args.out.mkdir(parents=True,exist_ok=True)
            if args.command=='profile': profile(data,args.out/'throughput.json')
            else: smoke(data,args.out)
        elif args.command=='predict':
            from .train import predict
            import numpy as np
            if args.out.exists(): raise FileExistsError(args.out)
            args.out.parent.mkdir(parents=True,exist_ok=True); np.save(args.out,predict(data,args.checkpoint,args.device))
        else:
            from .model import Config
            from .train import train
            cfg=Config(**read_json(args.config))
            with Budget(BUDGET,'verify') as budget:
                if args.command=='train': train(data,cfg,args.origin,args.out,args.device,args.epochs,budget)
                else: write_json(args.out/'backtest.json',experiment.folds(data,cfg,args.out,args.device,args.epochs,budget))

if __name__=='__main__': main()
