"""NumPy-only exact replay of registered DEV predictions; no fitting."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(identifier,origin,output):
    rows=json.loads((ROOT/'runs/all_dev_results.json').read_text());row=next(r for r in rows if r['id']==identifier)
    frozen=json.loads((ROOT/'runs/frozen.json').read_text());values=[]
    for seed in [42,1903,2026]:
        path=ROOT/f'runs/models/{row["config"]["name"]}/{seed}/{origin}/step{row["steps"]:04}.npy'
        assert sha(path)==row['input_hashes'][str(path.relative_to(ROOT)).replace('\\','/')]
        values.append(np.load(path,allow_pickle=False))
    mean=np.stack(values).astype(np.float64).mean(0);saved=ROOT/f'runs/development_mean/{identifier}/{origin}.npy'
    np.testing.assert_array_equal(mean,np.load(saved,allow_pickle=False));assert sha(saved)==frozen['mean_prediction_hashes'][str(saved.relative_to(ROOT)).replace('\\','/')]
    target=Path(output);assert target.suffix=='.npy' and not target.exists(),'Choose a new npy file'
    target.parent.mkdir(parents=True,exist_ok=True);np.save(target,mean)
    print(json.dumps({'shape':list(mean.shape),'sha256':sha(target),'saved_sha256':sha(saved),'exact_replay':True,'DEV_only':True}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--id',required=True);p.add_argument('--origin',type=int,choices=[720,864,1008],required=True);p.add_argument('--output',required=True);v=p.parse_args();main(v.id,v.origin,v.output)
