"""One frozen proposal: pinned Toto inference, no scoring or re-optimization."""
from pathlib import Path
import time,sys,gc,importlib.metadata as metadata
import actual_four as a
import numpy as np

def main():
    p,f=a.guard();R=a.R;assert not (R/'runs/model_verification.json').exists()
    import torch
    from toto2 import Toto2Model
    from runtime import inputs,forward,restore
    assert metadata.version('toto-2')=='2.0.0'
    torch.manual_seed(42);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    checkpoint=a.P/'foundation_toto_20261018/checkpoint'
    for name,digest in p['checkpoint']['files'].items():assert a.c.sha(checkpoint/name)==digest
    t=time.monotonic();model=Toto2Model.from_pretrained(checkpoint,local_files_only=True,token=False).to('cuda').eval()
    cfg=dict(name='logratio_c288',transform='logratio',context=288);data=a.c.Data();checks=[]
    for o in a.c.CONF+[1728]:
        x,last,scale=inputs(data.values,o,cfg);changed=data.values.copy();changed[o:]=1e12
        xx,ll,ss=inputs(changed,o,cfg);assert np.array_equal(x,xx) and np.array_equal(last,ll) and np.array_equal(scale,ss)
        raw,stats=forward(model,x);point=restore(raw[:,4].T.astype(np.float64),last,scale,cfg['transform'])
        again,_=forward(model,xx);assert np.array_equal(raw,again)
        out=R/'runs/forecasts'/f'{o}.npy';native=R/'runs/native'/f'{o}.npy'
        assert not out.exists();out.parent.mkdir(parents=True,exist_ok=True);native.parent.mkdir(parents=True,exist_ok=True)
        np.save(out,point);np.save(native,raw)
        a.write(out.with_suffix('.json'),dict(origin=o,sha256=a.c.sha(out),native_sha256=a.c.sha(native),protocol_sha256=a.c.sha(R/'protocol.json'),config=cfg,shape=list(point.shape),input_sha256=__import__('hashlib').sha256(x.tobytes()).hexdigest(),future_mutation_exact=True,**stats))
        checks.append(dict(origin=o,mutation_max_error=0.));print('ACTUAL_FOUR_FORECAST',o,stats,flush=True)
    del model;gc.collect();torch.cuda.empty_cache()
    model=Toto2Model.from_pretrained(checkpoint,local_files_only=True,token=False).to('cuda').eval()
    raw,_=forward(model,inputs(data.values,a.c.CONF[0],cfg)[0]);assert np.array_equal(raw,np.load(R/'runs/native'/f'{a.c.CONF[0]}.npy',allow_pickle=False))
    a.write(R/'runs/model_verification.json',dict(passed=True,checks=checks,reload_max_error=0.,protocol_sha256=a.c.sha(R/'protocol.json'),seconds=time.monotonic()-t,
        versions={n:metadata.version(n) for n in ['torch','toto-2','numpy','pandas']},cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),TF32=False,python=sys.version))
    print('ACTUAL_FOUR_INFERENCE_DONE',flush=True)

if __name__=='__main__':main()
