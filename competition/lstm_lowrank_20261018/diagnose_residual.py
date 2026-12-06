"""Registered read-only geometry of the no-regularizer forecasts; no labels/selection."""
import dataclasses,json
import numpy as np
import torch
import runner as r
def main():
    r.validate();r.a.runtime();data=r.a.Data();rows=[]
    for origin in r.DEV:
        cfg=r.configurations()[0];bank=r.Bank(data,origin,cfg,'cpu',training=False);b=bank.batch(predict=True)
        u,scale=r.history_basis(data.values[origin-288:origin]);u=torch.tensor(u,dtype=torch.float32)[None];scale=torch.tensor(scale,dtype=torch.float32)[None,:,None]
        for seed in r.SEEDS:
            cfg.seed=seed
            for step in r.STEPS:
                _,meta,hashes=r.load(cfg,origin,step);cp=torch.load(r.folder(cfg,origin)/f'step{step:04}.pt',map_location='cpu',weights_only=True)
                model=r.a.Model(cfg);model.load_state_dict(cp['state_dict']);model.eval()
                with torch.inference_mode():
                    out=model(b);wm=b['x'].mean(-1,keepdim=True);center=cfg.prior*b['base']+(1-cfg.prior)*(wm*b['sd'][None,:,None]+b['mu'][None,:,None])
                    residual=(out['location']-center)/scale;shared=u@(u.transpose(1,2)@residual);orth=residual-shared
                    total=float(residual.square().mean());fraction=float(orth.square().sum()/residual.square().sum().clamp_min(1e-20))
                rows.append({'origin':origin,'seed':seed,'step':step,'mean_dimensionless_residual_energy':total,'orthogonal_energy_fraction':fraction,'input_hashes':hashes})
    r.a.write_json(r.ROOT/'runs/none_residual_geometry.json',{'source_sha256':r.a.sha(__file__),'raw_prefix_only':True,'new_candidates_created':False,'device':'cpu','rows':rows})
    print(json.dumps({'rows':len(rows),'labels_read_for_diagnostic':False}))
if __name__=='__main__':main()
