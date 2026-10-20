"""NumPy-only saved DEV formula replay; works with packaged replay_inputs."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(identifier,origin,output):
    assert origin in [720,864,1008],'No CONF or official prediction in this empty-freeze experiment'
    p=read(ROOT/'protocol.json');reg=read(ROOT/'runs/registration.json');f=read(ROOT/'runs/frozen.json');rows=read(ROOT/'runs/all_dev_results.json')
    for name,h in reg['sources'].items():assert sha(ROOT/name)==h
    assert f['sources']==reg['sources'] and sha(ROOT/'runs/all_dev_results.json')==f['all_dev_results_sha256']
    r=next(x for x in rows if x['id']==identifier);source_names={'B'} if r['route']=='B' else {'B',r['member'],'N' if r['route']=='A' else 'C'};v={}
    for name in source_names:
        relative=f'{p["source_paths"][name]}/{origin}.npy';local=ROOT/f'replay_inputs/{name}/{origin}.npy';path=local if local.exists() else PROJECT/relative
        assert sha(path)==p['source_prediction_sha256'][relative];v[name]=np.load(path,allow_pickle=False).astype(np.float64)
    if r['route']=='B':value=v['B'].copy()
    else:
        reference='N' if r['route']=='A' else 'C';value=v['B']+.525*r['alpha']*(v[r['member']]-v[reference])
        if r['route']=='D':value=np.maximum(value,0)
    saved=ROOT/f'runs/dev_predictions/{identifier}/{origin}.npy';assert sha(saved)==r['prediction_sha256'][str(origin)]
    np.testing.assert_array_equal(value,np.load(saved,allow_pickle=False));assert value.shape==(289,217) and np.isfinite(value).all() and (value>=0).all()
    target=Path(output);assert not target.exists() and target.suffix=='.npy';target.parent.mkdir(parents=True,exist_ok=True);np.save(target,value)
    print(json.dumps({'exact_replay':True,'shape':list(value.shape),'sha256':sha(target),'DEV_only':True,'selected_for_CONF':any(x['id']==identifier for x in f['candidates'])}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--id',required=True);p.add_argument('--origin',type=int,required=True,choices=[720,864,1008]);p.add_argument('--output',required=True);a=p.parse_args();main(a.id,a.origin,a.output)
