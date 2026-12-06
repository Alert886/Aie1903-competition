"""Verify pinned packages, imports and CUDA LSTM training after restoration."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,io,json,importlib.metadata as metadata
from pathlib import Path
import torch
from chronos import Chronos2Pipeline
from timesfm3 import TimesFM3Evaluator

parser=argparse.ArgumentParser();parser.add_argument('--toto',action='store_true');args=parser.parse_args()
root=Path(__file__).resolve().parent
expected=json.loads((root/('toto.json' if args.toto else 'base.json')).read_text())
for package in expected['own']:
    actual=metadata.version(package['name'])
    assert actual==package['version'],(package['name'],actual,package['version'])
if args.toto:import toto2
assert torch.version.cuda=='13.0' and torch.cuda.is_available(),(torch.__version__,torch.version.cuda)
torch.manual_seed(42);torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
model=torch.nn.LSTM(4,8,batch_first=True).cuda().train();x=torch.randn(2,16,4,device='cuda')
y=model(x)[0];loss=y.square().mean();loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
buffer=io.BytesIO();torch.save(model.state_dict(),buffer);buffer.seek(0)
fresh=torch.nn.LSTM(4,8,batch_first=True).cuda();fresh.load_state_dict(torch.load(buffer,weights_only=True));model.eval();fresh.eval()
with torch.no_grad():torch.testing.assert_close(model(x)[0],fresh(x)[0],rtol=0,atol=0)
print(json.dumps(dict(environment='toto' if args.toto else 'base',torch=torch.__version__,cuda=torch.version.cuda,
    gpu=torch.cuda.get_device_name(0),capability=torch.cuda.get_device_capability(0),imports=True,lstm_forward_backward_reload=True)))
