"""Replay frozen research candidates; only NumPy and Python standard library.

From competition/: python fusion_refine_20261018/predict_frozen.py --origin 1728 --output result.csv
Optional --candidate precision_exclude_RMSE. Existing outputs are never replaced.
This operates on already computed frozen forecasts, not model inference from raw data.
"""
from pathlib import Path
import argparse,csv,datetime,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def load_manifest():
    m=read(ROOT/'replay_manifest.json')
    for p,h in m['source_sha256'].items():
        if sha(PROJECT/p)!=h:raise ValueError('Source mismatch: '+p)
    f=read(ROOT/'runs/frozen.json')
    for name,r in m['candidates'].items():
        frozen=next(x for x in f['selected'] if x['name']==name)
        if frozen['structure']!=r['structure'] or frozen['coefficients']!=r['coefficients']:raise ValueError('Recipe mismatch')
    for e in m['inputs'].values():
        for rec in e.values():
            if sha(PROJECT/rec['path'])!=rec['sha256']:raise ValueError('Input mismatch: '+rec['path'])
    for r in m['candidates'].values():
        for rec in r['predictions'].values():
            if sha(PROJECT/rec['path'])!=rec['sha256']:raise ValueError('Saved candidate mismatch: '+rec['path'])
    return m
def rebuild(origin,candidate=None,manifest=None):
    m=load_manifest() if manifest is None else manifest
    name=m['default_candidate'] if candidate is None else candidate
    if name not in m['candidates'] or str(origin) not in m['inputs']:raise ValueError('Unknown frozen candidate or origin')
    recipe=m['candidates'][name];e=m['inputs'][str(origin)]
    b=np.load(PROJECT/e['baseline']['path'],allow_pickle=False)
    raw=np.load(PROJECT/e['toto']['path'],allow_pickle=False);meta=read(PROJECT/e['metadata']['path'])
    if raw.shape!=(217,9,289) or meta['sha256']!=e['toto']['sha256']:raise ValueError('Toto metadata mismatch')
    lo,q,hi=[raw[:,meta['quantiles'].index(a),:].T for a in [.1,.5,.9]]
    delta=(q-b)*(b/(b+1e6));structure=recipe['structure']
    if structure=='uniform':d=np.stack([delta,b],axis=-1)
    else:
        width=np.maximum(hi-lo,0.)
        if structure=='precision':r=(2*q+1)/(2*q+width+1)
        elif structure=='signal':r=abs(q-b)/(abs(q-b)+.5*width+1)
        else:raise ValueError('Unknown structure')
        d=np.stack([delta*r,delta*(1-r),b],axis=-1)
    p=b+d@np.array(recipe['coefficients'])
    saved=np.load(PROJECT/recipe['predictions'][str(origin)]['path'],allow_pickle=False)
    if p.shape!=(289,217) or not np.isfinite(p).all() or (p<0).any():raise ValueError('Invalid values')
    if not np.allclose(p,saved,rtol=1e-12,atol=1e-7):raise ValueError('Frozen forecast mismatch')
    start=datetime.datetime.fromisoformat(m['timeline_start'])+datetime.timedelta(minutes=5*origin)
    ts=[(start+datetime.timedelta(minutes=5*h)).strftime('%Y-%m-%d %H:%M:%S') for h in range(289)]
    return p,ts,m['columns'],float(abs(p-saved).max())
def write_official(path,p,ts,columns):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    if p.shape!=(289,217) or len(ts)!=289 or len(columns)!=217:raise ValueError('Wrong official shape')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['timestamp',*columns])
        for t,row in zip(ts,p):w.writerow([t,*[f'{float(x):.10f}' for x in row]])
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--origin',required=True,type=int);ap.add_argument('--candidate');ap.add_argument('--output',required=True,type=Path);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    p,ts,cols,error=rebuild(a.origin,a.candidate)
    if a.output.suffix.lower()=='.csv':write_official(a.output,p,ts,cols)
    elif a.output.suffix.lower()=='.npy':
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('xb') as f:np.save(f,p)
    else:raise ValueError('Output must end in .csv or .npy')
    print(json.dumps(dict(origin=a.origin,maximum_float64_difference=error,output=str(a.output),sha256=sha(a.output),CPU_only=True),ensure_ascii=False))
if __name__=='__main__':main()
