"""CPU replay of the first frozen gate using only its seven-origin compact inputs.

Usage: python foundation_gate_20261018/predict_frozen.py --origin 1728 --output result.csv
.csv emits official timestamp+217 columns.
The output must not already exist. No search cache, torch, or training data is needed.
"""
from pathlib import Path
import argparse,csv,datetime,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write_official(path,values,timestamps,columns):
    path=Path(path)
    if path.exists():raise FileExistsError('Output already exists: '+str(path))
    if values.shape!=(289,217) or len(timestamps)!=289 or len(columns)!=217:raise ValueError('Unexpected forecast shape')
    if not np.isfinite(values).all() or (values<0).any():raise ValueError('Invalid prediction values')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',newline='',encoding='utf-8') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['timestamp',*columns])
        for t,row in zip(timestamps,values):writer.writerow([t,*[f'{float(x):.10f}' for x in row]])
def load_manifest():
    m=read(ROOT/'replay_manifest.json')
    for name,h in m['required_source_sha256'].items():
        if sha(PROJECT/name)!=h:raise ValueError('Source binding mismatch: '+name)
    frozen=read(ROOT/'runs/frozen.json');chosen=frozen['selected'][0]
    if chosen['name']!=m['candidate'] or chosen['coefficients']!=m['coefficients'] or chosen['gate']!=m['gate']:
        raise ValueError('Replay recipe does not match first frozen candidate')
    if m['coefficients'][1]!=0.:raise ValueError('This compact replay requires exactly zero univariate coefficient')
    # Full compact package checks are cheap and bind all seven origins explicitly.
    for entry in m['origins'].values():
        for key in ['baseline','toto_joint','toto_metadata','expected_candidate']:
            record=entry[key]
            if sha(PROJECT/record['path'])!=record['sha256']:raise ValueError('Input hash mismatch: '+record['path'])
    return m
def rebuild(origin,manifest=None):
    m=load_manifest() if manifest is None else manifest
    if str(origin) not in m['origins']:raise ValueError('Origin not in frozen replay manifest')
    entry=m['origins'][str(origin)]
    b=np.load(PROJECT/entry['baseline']['path'],allow_pickle=False)
    raw=np.load(PROJECT/entry['toto_joint']['path'],allow_pickle=False)
    meta=read(PROJECT/entry['toto_metadata']['path'])
    if raw.shape!=(217,9,289) or meta['sha256']!=entry['toto_joint']['sha256']:raise ValueError('Toto array/metadata mismatch')
    q=raw[:,meta['quantiles'].index(.5),:].T
    weight,zero,cal=m['coefficients'];gate=m['gate']
    if gate['positive_only'] or gate['threshold']!=1e6:raise ValueError('Unexpected compact gate')
    p=b*(1+cal)+weight*((q-b)*(b/(b+gate['threshold'])))
    expected=np.load(PROJECT/entry['expected_candidate']['path'],allow_pickle=False)
    if p.shape!=(289,217) or not np.isfinite(p).all() or (p<0).any():raise ValueError('Invalid prediction')
    if not np.allclose(p,expected,rtol=1e-12,atol=1e-7):raise ValueError('Float64 replay disagrees with frozen candidate')
    start=datetime.datetime.fromisoformat(m['timeline_start'])+datetime.timedelta(minutes=origin*5)
    timestamps=[(start+datetime.timedelta(minutes=i*5)).strftime('%Y-%m-%d %H:%M:%S') for i in range(289)]
    return p,timestamps,m['columns'],float(abs(p-expected).max())
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--origin',type=int,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():raise FileExistsError('Output already exists: '+str(args.output))
    m=load_manifest();p,timestamps,columns,error=rebuild(args.origin,m)
    if args.output.suffix.lower()=='.csv':write_official(args.output,p,timestamps,columns)
    elif args.output.suffix.lower()=='.npy':
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('xb') as f:np.save(f,p)
    else:raise ValueError('Output extension must be.csv or.npy')
    print(json.dumps(dict(origin=args.origin,output=str(args.output),sha256=sha(args.output),
        values_shape=[289,217],CSV_columns=218 if args.output.suffix.lower()=='.csv' else None,
        maximum_float64_difference=error,CPU_only=True),ensure_ascii=False))
if __name__=='__main__':main()
