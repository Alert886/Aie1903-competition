"""Reproduce frozen original-data-only candidates for the seven registered origins."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def predict(family,candidate,origin,device='cpu'):
    catalog=read(ROOT/'runs/frozen_predict_catalog.json')
    assert origin in catalog['origins']
    key=f'{family}/{candidate}';entry=catalog['candidates'][key]
    for relative,h in entry['input_hashes'].items():assert sha(ROOT/relative)==h,relative
    if family=='cache':
        pred=sum(weight*np.load(ROOT/relative.format(origin=origin)) for relative,weight in entry['members'].items())
    else:
        import reconstruction as r  # Optional Torch path; cache replay needs NumPy only.
        model_predictions=[]
        for template in entry['checkpoints']:
            model,bank=r.load(ROOT/template.format(origin=origin),origin,device)
            model_predictions.append(r.infer(model,bank))
        pred=np.mean(model_predictions,axis=0)
    assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
    if family=='cache':assert hashlib.sha256(pred.tobytes(order='C')).hexdigest()==entry['output_array_sha256'][str(origin)]
    return pred

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',choices=['cache','ssl'],default='cache')
    p.add_argument('--candidate',default='head09_alpha0p25');p.add_argument('--origin',type=int,default=1728)
    p.add_argument('--device',default='cpu');p.add_argument('--output',required=True);a=p.parse_args()
    pred=predict(a.family,a.candidate,a.origin,a.device)
    if Path(a.output).suffix=='.npy':np.save(a.output,pred)
    else:
        catalog=read(ROOT/'runs/frozen_predict_catalog.json')
        with Path(a.output).open('w',encoding='utf-8',newline='') as stream:
            writer=csv.writer(stream,lineterminator='\n');writer.writerow(['timestamp',*catalog['columns']])
            for stamp,row in zip(catalog['timestamps'][str(a.origin)],pred):writer.writerow([stamp,*row.tolist()])
    if a.family=='cache':
        catalog=read(ROOT/'runs/frozen_predict_catalog.json');entry=catalog['candidates'][f'cache/{a.candidate}']
        expected=entry['output_npy_sha256'] if Path(a.output).suffix=='.npy' else entry['output_official_csv_sha256']
        if str(a.origin) in expected:assert sha(a.output)==expected[str(a.origin)]
    print(json.dumps({'shape':list(pred.shape),'output':a.output,'sha256':sha(a.output),'family':a.family,'origin':a.origin}))
