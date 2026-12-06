"""NumPy-only cached forecast replay; does not run the foundation model."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np

ROOT=Path(__file__).resolve().parent;P=ROOT.parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--origin',type=int,default=1728)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads((ROOT/'replay_manifest.json').read_text(encoding='utf-8'))
    assert sha(__file__)==manifest['source_sha256']
    record=manifest['origins'][str(args.origin)]
    arrays={}
    for name,entry in record['inputs'].items():
        path=P/entry['path'];assert sha(path)==entry['sha256'],str(path)
        a=np.load(path,allow_pickle=False).astype(np.float64)
        assert a.shape==(289,217) and np.isfinite(a).all()
        arrays[name]=a
    g,point,prior=(arrays[k] for k in ['current','point','prior'])
    d=np.clip(g/(g+1e6)*(point-prior),-.5*g,.5*g)
    prediction=g+np.stack([d,g],-1)@np.array(manifest['coefficients'])
    expected=record['expected'];path=P/expected['path']
    assert sha(path)==expected['sha256']
    saved=np.load(path,allow_pickle=False)
    np.testing.assert_allclose(prediction,saved,rtol=1e-14,atol=1e-8)
    assert not args.output.exists(),str(args.output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.suffix=='.npy':
        with args.output.open('wb') as stream:np.save(stream,prediction)
    elif args.output.suffix=='.csv':
        assert args.origin==1728,'Official timestamps are provided only for final origin.'
        import csv
        with args.output.open('w',encoding='utf-8',newline='') as stream:
            writer=csv.writer(stream,lineterminator=manifest['csv_lineterminator'])
            writer.writerow(['timestamp']+manifest['columns'])
            for timestamp,row in zip(manifest['timestamps'],prediction):
                writer.writerow([timestamp]+[f'{float(x):.10f}' for x in row])
        assert sha(args.output)==manifest['official_csv_sha256'],'CSV mismatch; use recorded NumPy runtime.'
    else:raise ValueError('Output must end in .npy or .csv')
    print(json.dumps(dict(origin=args.origin,max_abs=float(abs(prediction-saved).max()),
                         output=str(args.output),sha256=sha(args.output))))

if __name__=='__main__':main()
