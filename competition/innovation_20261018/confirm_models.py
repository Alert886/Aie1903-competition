"""Generate only frozen ensemble members; no selection or metric scoring here."""
import argparse,importlib.util
import joint
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main(family):
    f=joint.frozen();names={e['config'] for row in f['selected'] for e,w in zip(f['experts'],row['coefficients'][:-1]) if e['family']==family and w!=0}
    if not names:print('NO_SELECTED_MEMBER',family);return
    directory,_,_=joint.FAMILIES[family];root=joint.ROOT.parent/directory
    import torch
    torch.manual_seed(42);torch.set_num_threads(4)
    if family=='moirai':
        m=load(root/'moirai_run.py','moirai_inference');m.guard();model=m.load_module('cuda')
        for cfg in m.configs():
            if cfg['name'] not in names:continue
            for o in joint.c.CONF+[1728]:
                import time,numpy as np
                dest=root/'runs/native'/cfg['name']/str(o);assert not (dest/'metadata.json').exists()
                start=time.monotonic();q=m.forecast(model,m.Data().values,o,cfg,32);dest.mkdir(parents=True,exist_ok=True)
                np.save(dest/'all_native_quantiles.npy',q);paths={}
                for quantile in m.QUANTILES:
                    idx=m.read(root/'checkpoint/config.json')['quantile_levels'].index(quantile)
                    path=root/'runs/experts'/m.expert_name(cfg,quantile)/f'{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,q[idx])
                    paths[str(quantile)]={'path':path.relative_to(joint.ROOT.parent).as_posix(),'sha256':m.sha(path)}
                m.write(dest/'metadata.json',dict(origin=o,config=cfg,protocol_sha256=m.sha(root/'protocol.json'),
                    source_lock_sha256=m.sha(root/'source_lock.json'),registered_predictions=paths,
                    native_quantiles_sha256=m.sha(dest/'all_native_quantiles.npy'),seconds=time.monotonic()-start,
                    joint_frozen_sha256=m.sha(joint.ROOT/'joint/frozen.json')))
                print('CONFIRM',family,cfg['name'],o,flush=True)
        return
    filename='run_v2.py' if family=='toto' else 'run.py';m=load(root/filename,family+'_inference');m.guard()
    if family=='toto':
        from toto2 import Toto2Model
        model=Toto2Model.from_pretrained(root/'checkpoint',local_files_only=True,token=False).to('cuda').eval()
    elif family=='granite':
        from tsfm_public.models.patchtst_fm import PatchTSTFMForPrediction
        model=PatchTSTFMForPrediction.from_pretrained(root/'checkpoint',local_files_only=True,token=False).to('cuda').eval()
    else:raise ValueError('TiRex coefficient is exactly zero; no extra inference registered')
    for cfg in m.configurations():
        if cfg['name'] in names:
            for o in joint.c.CONF+[1728]:m.forecast(model,o,cfg)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('family',choices=['toto','moirai','granite']);main(p.parse_args().family)
