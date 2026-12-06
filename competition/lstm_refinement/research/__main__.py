import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
from pathlib import Path
from .common import ROOT,BUDGET,Budget,Data,read_json,write_json
from .model import Config
from . import experiment

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ['search','stability','freeze','finalize','benchmark','verify']:
        p=sub.add_parser(name); p.add_argument('--out',type=Path,default=ROOT/'runs/main')
        if name=='search': p.add_argument('--configs',type=Path)
        if name=='stability': p.add_argument('--extra',type=Path,nargs='*',default=[])
    for name in ['train','backtest']:
        p=sub.add_parser(name); p.add_argument('--config',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
        p.add_argument('--origin',type=int,choices=[720,864,1008],default=864); p.add_argument('--epochs',type=int,default=20)
    p=sub.add_parser('predict'); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); data=Data()
    if args.command=='search': experiment.search(data,args.out,args.device,[Config(**c) for c in read_json(args.configs)] if args.configs else None)
    elif args.command=='stability': experiment.stability(data,args.out,args.device,args.extra)
    elif args.command=='freeze': experiment.freeze(data,args.out)
    elif args.command=='verify': experiment.verify(data,args.out); print('FROZEN_VERIFIED')
    elif args.command=='finalize': experiment.final(data,args.out,args.device)
    elif args.command=='benchmark': experiment.benchmark(data,args.out,args.device)
    elif args.command=='predict':
        import numpy as np
        from .train import predict
        if args.out.exists(): raise FileExistsError(args.out)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        np.save(args.out,predict(data,args.checkpoint,args.device))
    else:
        from .train import train
        cfg=Config(**read_json(args.config))
        with Budget(BUDGET,'verify') as budget:
            if args.command=='train': train(data,cfg,args.origin,args.out,args.device,args.epochs,budget)
            else: write_json(args.out/'backtest.json',experiment.folds(data,cfg,args.out,args.device,args.epochs,budget))
if __name__=='__main__': main()
