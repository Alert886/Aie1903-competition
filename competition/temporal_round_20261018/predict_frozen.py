"""CPU replay of the retained fixed competition candidate; no fitting or downloads."""
from pathlib import Path
import argparse,csv,hashlib,json,sys,time
import numpy as np
R=Path(__file__).resolve().parent;P=R.parent
sys.path.insert(0,str(P/'distribution_shape_20261018'));import experiment as e

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load_manifest():
    m=read(R/'replay_manifest.json')
    for name,h in m['required_source_sha256'].items():
        if sha(P/name)!=h:raise ValueError('Source changed: '+name)
    f=read(R/'joint_frozen.json');chosen=f['selected'][0]
    if chosen['name']!=m['candidate'] or chosen['coefficients']!=m['coefficients'] or chosen['directions']!=m['directions']:
        raise ValueError('Recipe differs from first frozen candidate')
    if sha(P/m['training_data']['path'])!=m['training_data']['sha256']:raise ValueError('Training data changed')
    if any(name not in {v['name'] for v in e.CONFIGS} for name in m['directions']):
        raise ValueError('This compact replay is limited to the retained distribution-shape recipe')
    for o,row in m['origins'].items():
        for key in ['baseline','expected_prediction']:
            if sha(P/row[key]['path'])!=row[key]['sha256']:raise ValueError('Input changed: '+row[key]['path'])
    return m

def rebuild(origin,manifest=None):
    m=load_manifest() if manifest is None else manifest
    if str(origin) not in m['origins']:raise ValueError('Origin outside fixed recorded experiment')
    entry=m['origins'][str(origin)];g=np.load(P/entry['baseline']['path'],allow_pickle=False).astype(np.float64)
    a=e.values();parts=[]
    for name in m['directions']:
        cfg=next(v for v in e.CONFIGS if v['name']==name);parts.append(e.delta_for(a,origin,g,cfg))
    d=np.stack(parts+[g],-1)/1e6
    p=(g/1e6+d@np.array(m['coefficients']))*1e6
    expected=np.load(P/entry['expected_prediction']['path'],allow_pickle=False)
    if not np.array_equal(p,expected):raise ValueError('Replay differs from audited cached candidate')
    if p.shape!=(289,217) or not np.isfinite(p).all() or (p<0).any():raise ValueError('Invalid forecast')
    return p

def save_csv(path,p,entry,columns):
    path=Path(path)
    if path.exists():raise FileExistsError('Choose a new output path; existing file preserved: '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',newline='',encoding='utf8') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['timestamp',*columns])
        for timestamp,row in zip(entry['timestamps'],p):writer.writerow([timestamp,*[f'{float(x):.10f}' for x in row]])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--origin',type=int,default=1728)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    start=time.perf_counter();m=load_manifest();p=rebuild(args.origin,m)
    save_csv(args.output,p,m['origins'][str(args.origin)],m['columns'])
    if args.origin==1728 and sha(args.output)!=m['official_csv_sha256']:raise ValueError('CSV byte check failed')
    print(json.dumps(dict(candidate=m['candidate'],origin=args.origin,shape=list(p.shape),
        output=str(args.output),sha256=sha(args.output),seconds=time.perf_counter()-start),ensure_ascii=False))

if __name__=='__main__':main()
