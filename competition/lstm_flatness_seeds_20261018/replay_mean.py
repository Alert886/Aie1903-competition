"""NumPy-only replay of a saved DEV mean; no fitting and no contest submission."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(role,origin,output):
    rows=json.loads((ROOT/'runs/all_dev_results.json').read_text());row=next(r for r in rows if r['role']==role)
    frozen=json.loads((ROOT/'runs/frozen.json').read_text());values=[]
    for name,h in row['input_hashes'].items():assert sha(PROJECT/name)==h,name
    for seed in [42,1903,2026]:
        if seed==42:
            method,readout=('normal_sam005','swa50') if role=='candidate' else ('normal_adamw','raw')
            path=PROJECT/f'lstm_flatness_20261018/runs/models/{method}/42/{origin}/{readout}_0600.npy'
        else:path=ROOT/f'runs/models/{role}/{seed}/{origin}/prediction.npy'
        values.append(np.load(path,allow_pickle=False))
    mean=np.stack(values).astype(np.float64).mean(0);saved=ROOT/f'runs/development_mean/{role}/{origin}.npy'
    np.testing.assert_array_equal(mean,np.load(saved,allow_pickle=False))
    assert sha(saved)==frozen['mean_prediction_hashes'][str(saved.relative_to(ROOT)).replace('\\','/')]
    target=Path(output);assert target.suffix=='.npy' and not target.exists(),'Choose a new .npy output'
    target.parent.mkdir(parents=True,exist_ok=True);np.save(target,mean)
    print(json.dumps({'shape':list(mean.shape),'sha256':sha(target),'saved_sha256':sha(saved),'exact_replay':True,'DEV_only':True}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--role',choices=['candidate','control'],default='candidate');p.add_argument('--origin',type=int,choices=[720,864,1008],required=True);p.add_argument('--output',required=True);args=p.parse_args();main(args.role,args.origin,args.output)
