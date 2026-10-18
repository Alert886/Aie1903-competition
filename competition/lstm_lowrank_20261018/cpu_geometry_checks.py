"""CPU prototype geometry/gradient checks, not a model-fitting experiment."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from regularizer import history_basis,penalty,combined
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent


def main():
    torch.set_num_threads(2);torch.manual_seed(42)
    raw=pd.read_csv(PROJECT/'lstm_scratch/data/cell_217_train.csv',nrows=720).iloc[:,1:].to_numpy(dtype=np.float64)
    cutoff=576;u,scale=history_basis(raw[cutoff-288:cutoff]);changed=raw.copy();changed[cutoff:]*=19
    u2,s2=history_basis(changed[cutoff-288:cutoff]);np.testing.assert_array_equal(scale,s2)
    projection=u@u.T;np.testing.assert_allclose(projection,u2@u2.T,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(u.T@u,np.eye(8),atol=1e-12,rtol=1e-12)
    U=torch.tensor(u,dtype=torch.float64)[None];s=torch.tensor(scale,dtype=torch.float64)[None]
    r=torch.randn(1,217,289,dtype=torch.float64);center=torch.randn_like(r);location=(center+s[...,None]*r).detach().requires_grad_(True)
    weight=torch.ones(1,1,289,dtype=torch.float64);weight[...,144:]=0
    value=penalty(location,center,s,weight,U,'orthogonal');value.backward();assert torch.isfinite(location.grad).all()
    orth=r-U@(U.transpose(1,2)@r)
    analytical=2*orth*weight/(209*weight.sum())/s[...,None]
    torch.testing.assert_close(location.grad,analytical,atol=1e-12,rtol=1e-12)
    altered=location.detach().clone();altered[...,144:]+=123
    torch.testing.assert_close(value.detach(),penalty(altered,center,s,weight,U,'orthogonal'),atol=0,rtol=0)
    shared=U@torch.randn(1,8,289,dtype=torch.float64)
    zero=penalty(center+s[...,None]*shared,center,s,weight,U,'orthogonal');assert zero<1e-25
    signed=U*torch.tensor([1,-1,1,-1,1,-1,1,-1],dtype=torch.float64)[None,None]
    torch.testing.assert_close(value,penalty(location,center,s,weight,signed,'orthogonal'),atol=0,rtol=0)
    torch.testing.assert_close(value,penalty(location*3,center*3,s*3,weight,U,'orthogonal'),atol=1e-12,rtol=1e-12)
    iso=penalty(location,center,s,weight,U,'isotropic');torch.testing.assert_close(iso,(r.square()*weight).sum()/(217*weight.sum()),atol=1e-12,rtol=1e-12)
    original=torch.tensor(-0.,dtype=torch.float32);assert combined(original,value,0) is original
    report={'cpu_only':True,'no_forecast_training':True,'no_prediction_cache_read':True,'no_development_metrics':True,
            'history_basis_prefix_invariant_at_1e12_tolerance':True,'orthonormal_basis':True,'exact_masked_loss_invariance':True,
            'sign_invariant':True,'gradient_matches_analytic':True,'shared_direction_penalty':float(zero),
            'isotropic_formula':True,'dimensionless_scale_check':True,'zero_lambda_original_object_identity':True,
            'remaining_before_GPU':['Full runner source registration','same-initialization/sampler matched LSTM short-step check','step289 old-seasonal boundary','saved basis cache SHA and LSTM checkpoint reload'],
            'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'regularizer.py',Path(__file__)]}}
    (ROOT/'research/cpu_geometry_checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report))


if __name__=='__main__':main()
