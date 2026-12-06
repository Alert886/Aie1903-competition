"""Saved DEV checkpoint replay; never fits or reselects a model."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import flatness as f


def main(name,origin,step,readout,output,device):
    f.validate();f.a.runtime();cfg=next(c for c in f.configurations() if c.name==name)
    assert not cfg.diagnostic_only or readout=='raw'
    stem=f.folder(cfg,origin)/f'{readout}_{step:04}'
    cp=torch.load(str(stem)+'.pt',map_location=device,weights_only=True)
    assert cp['identity']['sources']==f.stamp() and cp['identity']['origin']==origin
    assert cp['readout']==readout and cp['macro_step']==step
    model=f.a.Model(cfg).to(device);model.load_state_dict(cp['state_dict'])
    pred=f.a.infer(model,f.a.Bank(f.a.Data(),origin,cfg,device,training=False))
    saved=np.load(str(stem)+'.npy')
    if device=='cuda':np.testing.assert_array_equal(pred,saved)
    target=Path(output);assert target.suffix=='.npy' and not target.exists(),'Choose a new .npy output'
    target.parent.mkdir(parents=True,exist_ok=True);np.save(target,pred)
    print(json.dumps({'output_sha256':f.a.sha(target),'weight_sha256':f.a.sha(str(stem)+'.pt'),'shape':list(pred.shape),
        'device':device,'max_abs_saved_delta':float(np.max(np.abs(pred-saved)))}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--origin',type=int,choices=f.DEV,required=True)
    p.add_argument('--step',type=int,choices=f.STEPS,required=True);p.add_argument('--readout',choices=f.READOUTS,required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=p.parse_args()
    main(args.config,args.origin,args.step,args.readout,args.output,args.device)
