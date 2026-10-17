"""Pinned official Moirai2 inference; no future targets or finetuning."""
from pathlib import Path
import argparse, hashlib, json, os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.dont_write_bytecode = True
import numpy as np
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / 'lstm_scratch'))
from lstm_lab.core import Data
DEV = [720, 864, 1008]
QUANTILES = [.3, .4, .5]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
def configs():
    return [dict(transform=t, context=c, name=f'{t}_c{c}')
            for t in ['raw', 'asinh'] for c in [288, 576, 'full']]
def expert_name(cfg, q): return cfg['name'] + f'_q{round(100*q):02}'
def guard():
    protocol = read(ROOT / 'protocol.json')
    assert protocol['inference_sha256'] == sha(__file__)
    lock = read(ROOT / 'source_lock.json')
    assert sha(ROOT / 'source_lock.json') == protocol['source_lock_sha256']
    for n, h in lock['checkpoint_sha256'].items():
        assert sha(ROOT / 'checkpoint' / n) == h
    assert protocol['data'] == Data().fingerprint
    return protocol
def arrays(values, origin, cfg):
    h = np.ascontiguousarray(values[:origin], dtype=np.float64)
    assert len(h) == origin and np.isfinite(h).all()
    scale = np.maximum(h.mean(0), 1.) if cfg['transform'] == 'asinh' else np.ones(h.shape[1])
    length = origin if cfg['context'] == 'full' else min(origin, cfg['context'])
    x = h[-length:]
    if cfg['transform'] == 'asinh': x = np.arcsinh(x / scale)
    return np.ascontiguousarray(x.T, dtype=np.float32), scale
def load_module(device):
    import torch
    from safetensors.torch import load_model
    from uni2ts.model.moirai2 import Moirai2Module
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    module = Moirai2Module(**read(ROOT / 'checkpoint/config.json'))
    load_model(module, str(ROOT / 'checkpoint/model.safetensors'), strict=True)
    return module.to(device).eval()
def forecast(module, values, origin, cfg, batch_size=32):
    import torch
    from uni2ts.model.moirai2 import Moirai2Forecast
    x, scale = arrays(values, origin, cfg)
    model = Moirai2Forecast(prediction_length=289, target_dim=1,
        feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
        context_length=x.shape[1], module=module).to(next(module.parameters()).device).eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            pred = model.predict([a.copy() for a in x[start:start+batch_size]])
            assert pred.shape == (min(batch_size, len(x)-start), 9, 289), pred.shape
            out.append(pred)
    q = np.concatenate(out, axis=0).transpose(1, 2, 0).astype(np.float64)
    if cfg['transform'] == 'asinh': q = np.sinh(q) * scale[None, None, :]
    q = np.maximum(q, 0.)
    assert q.shape == (9, 289, values.shape[1]) and np.isfinite(q).all()
    return q
def smoke(device):
    guard()
    import torch, importlib.metadata as md
    start = time.perf_counter(); data = Data(); module = load_module(device)
    cfg = configs()[3]; values = data.values[:, :2].copy(); changed = values.copy(); changed[720:] = 1e13
    p = forecast(module, values, 720, cfg, 2)
    q = forecast(module, changed, 720, cfg, 2)
    assert np.array_equal(p, q)
    module2 = load_module(device); r = forecast(module2, values, 720, cfg, 2)
    assert np.array_equal(p, r)
    for cfg2 in configs():
        a, b = arrays(values, 720, cfg2); c, d = arrays(changed, 720, cfg2)
        assert np.array_equal(a, c) and np.array_equal(b, d)
    np.save(ROOT / f'smoke_{device}.npy', p)
    info = dict(device=device, input_series=2, shape=list(p.shape), horizon=289,
        future_mutation_exact=True, weight_reload_exact=True, all_transform_inputs_causal=True,
        seconds=time.perf_counter()-start, parameter_count=sum(p.numel() for p in module.parameters()),
        python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
        GPU=torch.cuda.get_device_name() if device=='cuda' else None,
        official_source_modified=False, source_lock_sha256=sha(ROOT/'source_lock.json'),
        dependencies={d.metadata['Name']:d.version for d in md.distributions()})
    cpu = ROOT / 'smoke_cpu.npy'
    if device == 'cuda' and cpu.exists():
        a = np.load(cpu, allow_pickle=False)
        info['cpu_gpu_max_absolute'] = float(abs(a-p).max())
        info['cpu_gpu_max_relative'] = float((abs(a-p)/np.maximum(abs(a),1.)).max())
    write(ROOT / f'smoke_{device}.json', info)
    print('SMOKE_OK',device,p.shape,round(info['seconds'],3),flush=True)
def infer(device, origins, batch_size):
    protocol = guard()
    assert (ROOT / f'smoke_{device}.json').exists()
    if set(origins) - set(DEV):
        assert (ROOT/'CONF_AUTHORIZED.json').exists(), 'CONF requires separate root authorization'
    import torch
    data = Data(); module = load_module(device)
    for cfg in configs():
        for o in origins:
            dest = ROOT/'runs/native'/cfg['name']/str(o)
            if (dest/'metadata.json').exists():
                old = read(dest/'metadata.json')
                assert old['protocol_sha256']==sha(ROOT/'protocol.json')
                assert all(sha(PROJECT/p['path'])==p['sha256'] for p in old['registered_predictions'].values())
                continue
            if device=='cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            q = forecast(module,data.values,o,cfg,batch_size)
            if device=='cuda': torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            dest.mkdir(parents=True,exist_ok=True); np.save(dest/'all_native_quantiles.npy',q)
            paths={}
            for quantile in QUANTILES:
                idx=read(ROOT/'checkpoint/config.json')['quantile_levels'].index(quantile)
                path=ROOT/'runs/experts'/expert_name(cfg,quantile)/f'{o}.npy'
                path.parent.mkdir(parents=True,exist_ok=True); np.save(path,q[idx])
                paths[str(quantile)]={'path':path.relative_to(PROJECT).as_posix(),'sha256':sha(path)}
            info=dict(origin=o,config=cfg,seconds=elapsed,device=device,batch_size=batch_size,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
                input_last_visible_row=o-1,prediction_first_row=o,prediction_last_row=o+288,
                prefix_sha256=hashlib.sha256(np.ascontiguousarray(data.values[:o]).tobytes()).hexdigest(),
                protocol_sha256=sha(ROOT/'protocol.json'), source_lock_sha256=sha(ROOT/'source_lock.json'),
                registered_predictions=paths,native_quantiles_sha256=sha(dest/'all_native_quantiles.npy'),
                quantile_crossing_count=int((np.diff(q,axis=0)<0).sum()))
            write(dest/'metadata.json',info)
            print('INFER',cfg['name'],o,round(elapsed,3),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('command',choices=['smoke','infer'])
    ap.add_argument('--device',default='cpu',choices=['cpu','cuda']); ap.add_argument('--origins',nargs='+',type=int,default=DEV)
    ap.add_argument('--batch-size',type=int,default=32); a=ap.parse_args()
    if a.command=='smoke': smoke(a.device)
    else: infer(a.device,a.origins,a.batch_size)
