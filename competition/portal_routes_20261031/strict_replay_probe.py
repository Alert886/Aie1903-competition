"""Validate a stricter runtime for future training; never overwrite old runs."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import dataclasses
import torch
import baseline
from common import *

def install_deterministic_interpolation():
    # The legacy CUDA linear-interpolation backward uses nondeterministic sums.
    # An equivalent fixed linear map uses deterministic GEMM under CUBLAS config.
    functional=torch.nn.functional
    original=functional.interpolate
    cache={}
    def interpolate(x,size=None,scale_factor=None,mode='nearest',align_corners=None,**kw):
        if x.ndim!=3 or mode!='linear' or align_corners is not True or scale_factor is not None:
            return original(x,size=size,scale_factor=scale_factor,mode=mode,align_corners=align_corners,**kw)
        length=int(size[0] if isinstance(size,(list,tuple)) else size)
        key=(x.shape[-1],length,x.device,x.dtype)
        if key not in cache:
            # This constant can be first requested by inference, then reused in
            # training. Inference tensors cannot be saved for autograd backward.
            with torch.inference_mode(False),torch.no_grad():
                eye=torch.eye(x.shape[-1],device=x.device,dtype=x.dtype)[None]
                cache[key]=original(eye,size=length,mode='linear',align_corners=True)[0]
        return x@cache[key]
    # Check forward and gradients against the original CPU operation, which is deterministic.
    x=torch.linspace(-2,3,2*3*73).reshape(2,3,73).requires_grad_()
    y=x.detach().clone().requires_grad_()
    a=original(x,size=289,mode='linear',align_corners=True)
    b=interpolate(y,size=289,mode='linear',align_corners=True)
    torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
    a.square().sum().backward();b.square().sum().backward()
    torch.testing.assert_close(x.grad,y.grad,rtol=1e-6,atol=1e-5)
    functional.interpolate=interpolate

def main():
    assert TRACK=='grid273'
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    install_deterministic_interpolation()
    baseline.RUN=RUN/'strict_training_replay_20261101'
    cfg=next(c for c in baseline.configs() if c.name=='mq_peer')
    predictions=[]
    for name in ['strict_a','strict_b']:
        baseline.train(dataclasses.replace(cfg,name=name),576)
        predictions.append(np.load(baseline.RUN/f'scratch/{name}/s42/576/prediction500.npy'))
    a,b=predictions
    result=dict(exact=bool(np.array_equal(a,b)),max_difference=float(abs(a-b).max()),
        mean_relative_difference=float(np.mean(abs(a-b)/np.maximum(b,1))),
        deterministic_algorithms=True,attention_backend='math',cublas_workspace=':4096:8',
        source=sha(__file__),warning='A new runtime, not a reconstruction of missing old weights.')
    write(baseline.RUN/'result.json',result);print('STRICT_REPLAY',result,flush=True)
    assert result['exact'], 'Strict runtime still failed exact prediction repeatability'

if __name__=='__main__':main()
