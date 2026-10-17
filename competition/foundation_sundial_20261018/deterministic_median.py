"""Local compatibility: exact PyTorch lower median+indices on CPU under strict mode.

Sundial's generation bookkeeping calls Tensor.median(dim=1), whose unused CUDA
tie indices lack a deterministic implementation. Keep official checkpoint code
unchanged and retain both lower-middle values and deterministic CPU tie indices.
This is separate from our final NumPy 384-draw midpoint median.
"""
import torch
from torch.overrides import TorchFunctionMode
class DeterministicMedian(TorchFunctionMode):
    def __torch_function__(self,func,types,args=(),kwargs=None):
        kwargs={} if kwargs is None else kwargs
        if func in (torch.Tensor.median,torch.median) and args and isinstance(args[0],torch.Tensor) and args[0].is_cuda and (len(args)>1 or 'dim' in kwargs):
            assert 'out' not in kwargs
            x=args[0];dim=args[1] if len(args)>1 else kwargs['dim'];keepdim=args[2] if len(args)>2 else kwargs.get('keepdim',False)
            result=torch.median(x.detach().cpu(),dim=dim,keepdim=keepdim)
            return torch.return_types.median((result.values.to(x.device),result.indices.to(x.device)))
        return func(*args,**kwargs)
def verify():
    torch.use_deterministic_algorithms(True)
    examples=[torch.tensor([[2.,1.,1.,4.],[9.,-1.,2.,3.]]),torch.tensor([[2.,1.,1.],[9.,-1.,2.]]),torch.arange(2*128*7,dtype=torch.float32).reshape(2,128,7).remainder(13)]
    for x in examples:
        for keepdim in [False,True]:
            expected=x.median(dim=1,keepdim=keepdim)
            with DeterministicMedian():actual=x.cuda().median(dim=1,keepdim=keepdim)
            assert torch.equal(expected.values,actual.values.cpu()) and torch.equal(expected.indices,actual.indices.cpu()) and actual.values.dtype==x.dtype and actual.values.is_cuda
    print('DETERMINISTIC_MEDIAN_COMPAT_PASS',len(examples)*2,'examples, ties/even/odd/keepdim/device/dtype',flush=True)
if __name__=='__main__':verify()
