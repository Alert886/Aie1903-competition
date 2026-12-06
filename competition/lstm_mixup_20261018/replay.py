"""Reproduce a saved checkpoint on its registered fold; no retraining or ensemble."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import mixup as m


def main(name,origin,step,output,device):
    m.validate();m.a.runtime()
    cfg=next(c for c in m.configurations() if c.name==name)
    folder=m.folder(cfg,origin);checkpoint=folder/f'step{step:04}.pt'
    cp=torch.load(checkpoint,map_location=device,weights_only=True)
    assert cp['identity']['sources']==m.stamp() and cp['identity']['origin']==origin and cp['step']==step
    assert cp['identity']['data']==m.a.Data().fingerprint
    model=m.Model(cfg).to(device);model.load_state_dict(cp['state_dict'])
    bank=m.a.Bank(m.a.Data(),origin,cfg,device,training=False)
    pred=m.infer(model,bank);saved=np.load(folder/f'prediction{step:04}.npy')
    if device=='cuda':np.testing.assert_array_equal(pred,saved)
    target=Path(output);assert not target.exists(),'Refuse to overwrite an existing output'
    target.parent.mkdir(parents=True,exist_ok=True);np.save(target,pred)
    print(json.dumps({'shape':list(pred.shape),'output':str(target),'sha256':m.a.sha(target),
        'checkpoint_sha256':m.a.sha(checkpoint),'device':device,'max_abs_saved_delta':float(np.max(np.abs(pred-saved)))}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--origin',type=int,choices=m.DEV,required=True)
    p.add_argument('--step',type=int,choices=m.STEPS,required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=p.parse_args()
    main(args.config,args.origin,args.step,args.output,args.device)
