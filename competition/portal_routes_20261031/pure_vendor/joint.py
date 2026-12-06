import dataclasses,math,numpy as np,torch
from torch import nn
from torch.nn import functional as F
import scratch_core as acc
from scratch_core import Bank as OriginalBank, Bank as PreviousBank, Config as PreviousConfig
from common import CELLS,THRESHOLDS,KEYS
from torch.nn.utils.parametrizations import orthogonal

class JointTargetRepresentation(nn.Module):
    def __init__(self,seed=42,width=128,rank=8,dtype=torch.float32):
        super().__init__();assert rank==8 and width==128
        # Auxiliary initialization must not advance the original CPU/dropout RNG.
        # Build on CPU before device transfer; only the CPU generator is seeded.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+820030)
            self.label_encoder=nn.Linear(12,rank,bias=False,dtype=dtype)
            orthogonal(self.label_encoder,'weight',orthogonal_map='matrix_exp',use_trivialization=True)
            self.projection=nn.Linear(width,rank,dtype=dtype)
        self.rank=rank

    def losses(self,hidden,batch):
        # hidden is the existing normalized decoder activation, before its head.
        target=batch['target'];mask=batch['mask'];n,c,horizon=target.shape
        assert horizon==289 and hidden.shape==(n*c,73,128)
        assert mask.shape==(n,1,289) and mask.dtype==torch.bool
        weights=self.label_encoder.weight
        target_blocks=target[...,:288].reshape(n,c,24,12)
        hidden_blocks=hidden[:,:72].reshape(n,c,24,3,128).mean(-2)
        complete=mask[...,:288].reshape(n,1,24,12).all(-1)
        reconstruction=[];alignment=[];ys=[];zs=[];counts=[]
        for window in range(n):
            valid=complete[window].expand(c,-1);count=int(valid.sum())
            counts.append(count)
            if not count:continue
            # Boolean selection precedes normalization/encoding. No clamped or
            # NaN future placeholder is read by the label branch.
            y=target_blocks[window][valid]
            mu=batch['mu'][:,None].expand(c,24)[valid,None]
            sd=batch['sd'][:,None].expand(c,24)[valid,None]
            y=(y-mu)/sd;features=hidden_blocks[window][valid]
            assert torch.isfinite(y).all() and torch.isfinite(features).all()
            z=F.linear(y,weights);reconstructed=z@weights;predicted=self.projection(features)
            reconstruction.append((reconstructed-y).square().mean())
            alignment.append((predicted-z).square().mean())
            ys.append(y);zs.append(z)
        zero=hidden.sum()*0+sum(p.sum()*0 for p in self.parameters())
        rec=torch.stack(reconstruction).mean() if reconstruction else zero
        align=torch.stack(alignment).mean() if alignment else zero
        with torch.no_grad():
            orth_error=(weights@weights.T-torch.eye(self.rank,device=weights.device,dtype=weights.dtype)).abs().max()
            if ys:
                all_y=torch.cat(ys);all_z=torch.cat(zs);recon=all_z@weights
                variance=all_z.var(0,unbiased=False)
                diagnostics=dict(latent_variance=variance.tolist(),reconstruction_relative_squared_error=float((recon-all_y).square().sum()/all_y.square().sum().clamp_min(1e-12)))
            else:diagnostics=dict(latent_variance=[0.]*self.rank,reconstruction_relative_squared_error=None)
            diagnostics.update(orthogonality_max_abs=float(orth_error),window_cell_block_counts=counts,
                valid_windows=len(reconstruction),visible_blocks_per_cell=[x//c for x in counts])
        return dict(reconstruction=rec,alignment=align,diagnostics=diagnostics)

    @staticmethod
    def combine(parts,alignment_weight):
        assert alignment_weight in (0.,.1)
        return parts['reconstruction']+alignment_weight*parts['alignment']

def optimization_step(main,parts,base,auxiliary,base_optimizer,aux_optimizer,beta):
    """Independent clipping preserves the beta=0 base update exactly.

    Both arms evaluate the same VJPs; the target-side gradients remain joint.
    This prototype is used only on synthetic CPU batches until registration.
    """
    assert beta in (0.,.1)
    base_parameters=list(base.parameters());aux_parameters=list(auxiliary.parameters())
    assert not ({id(p) for p in base_parameters}&{id(p) for p in aux_parameters})
    base_optimizer.zero_grad(set_to_none=True);aux_optimizer.zero_grad(set_to_none=True)
    main_grad=torch.autograd.grad(main,base_parameters,retain_graph=True)
    # Clipping mutates p.grad in place. Preserve the diagnostic preclip values
    # rather than returning aliases that will subsequently become clipped.
    main_grad_diagnostic=[g.detach().clone() for g in main_grad]
    reconstruction_grad=torch.autograd.grad(parts['reconstruction'],aux_parameters,retain_graph=True,allow_unused=True)
    align_grad=torch.autograd.grad(parts['alignment'],base_parameters+aux_parameters,allow_unused=True)
    assert all(torch.isfinite(g).all() for g in main_grad)
    assert all(g is None or torch.isfinite(g).all() for g in reconstruction_grad+align_grad)
    for p,g,a in zip(base_parameters,main_grad,align_grad[:len(base_parameters)]):
        p.grad=g if beta==0 or a is None else g+beta*a
    for p,g,a in zip(aux_parameters,reconstruction_grad,align_grad[len(base_parameters):]):
        gg=torch.zeros_like(p) if g is None else g
        aa=torch.zeros_like(p) if a is None else a
        p.grad=gg+beta*aa
    base_norm=torch.nn.utils.clip_grad_norm_(base_parameters,1.,error_if_nonfinite=True)
    aux_norm=torch.nn.utils.clip_grad_norm_(aux_parameters,1.,error_if_nonfinite=True)
    base_optimizer.step();aux_optimizer.step()
    return dict(base_gradient_norm=float(base_norm),auxiliary_gradient_norm=float(aux_norm),
        base_clip=1.,auxiliary_clip=1.,base_main_gradients=main_grad_diagnostic)
