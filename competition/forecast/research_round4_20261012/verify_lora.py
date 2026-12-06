"""Verify completed server LoRA runs, including loading the saved adapter."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from pilot import HERE,ROOT,Cache,load_cell217,read,save,sha,row
from common import score_flat


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'lora_gpu_run2')
    parser.add_argument('--reload',action='store_true')
    args=parser.parse_args()
    train,test,cols,values=load_cell217(ROOT/'data')
    reports={}
    for stage in ['tune','confirm','audit']:
        path=args.out/f'{stage}.json'
        if path.exists():reports[stage]=read(path)
    assert reports,'No completed LoRA fits'
    checks={'all_complete_fits':True,'hashes':True,'metrics_recomputed':True,'progression_gate':True}
    for i,(stage,r) in enumerate(reports.items()):
        assert r['training']['steps']==100
        assert r['training']['evaluation_mode_verified']
        assert r['training']['trainable_parameters']>0
        assert all('lora_' in n for n in r['training']['trainable_names'])
        for path,digest in r['hashes'].items():assert sha(path)==digest,path
        for name,digest in r['adapter_files'].items():assert sha(args.out/name)==digest,name
        if i:assert list(reports.values())[i-1]['candidate']['passes_gate']
        pack=np.load(args.out/f'{stage}_predictions.npz',allow_pickle=False)
        actual=values[r['origin']:r['origin']+289]
        ref=score_flat(actual,pack['base'])
        recomputed=row('chronos_lora_mix25',actual,pack['candidate'],ref)
        assert recomputed==r['candidate']
        assert pack['candidate'].shape==(289,217) and np.isfinite(pack['candidate']).all() and (pack['candidate']>=0).all()
        checks[f'{stage}_prediction_sha256']=sha(args.out/f'{stage}_predictions.npz')
    checks['adapter_reload_test']='not requested'
    if args.reload:
        from chronos import Chronos2Pipeline
        sys.path.insert(0,str(ROOT/'research_round3_20260924'))
        from fast_io_exact import predict_chronos_exact
        stage=list(reports)[-1]; report=reports[stage]; origin=report['origin']
        path=args.out/f'adapter_{origin}/finetuned-ckpt'
        model=Chronos2Pipeline.from_pretrained(str(path),device_map='cuda',local_files_only=True)
        old=np.load(args.out/f'{stage}_predictions.npz',allow_pickle=False)['chronos_tuned']
        ts=pd.DatetimeIndex(train.timestamp)
        pred=predict_chronos_exact(model,values[:origin],ts[:origin],ts[origin:origin+289]).mean(axis=-1)
        np.testing.assert_allclose(pred,old,rtol=1e-6,atol=.1)
        checks['adapter_reload_test']={'stage':stage,'passed':True,'max_abs_difference':float(np.max(np.abs(pred-old)))}
    save(args.out/'verification.json',checks)
    print(checks)


if __name__=='__main__':main()
