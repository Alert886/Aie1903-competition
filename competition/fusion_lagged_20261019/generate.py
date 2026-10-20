"""Lagged-origin Toto members: the same pinned Toto-2 1B forecast from origin o - j, kept only on target rows o..o+288."""
from pathlib import Path
import os
import sys
import time
import importlib.metadata as metadata
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / 'lstm_scratch'))
from lstm_lab.core import Data, sha, write_json, read_json

ORIGINS = [576, 720, 864, 1008, 1152, 1439, 1728]
LAGS = [0, 4, 8, 12, 16, 20, 24, 28]
CONTEXT = 576
H = 289
CHECKPOINT = P / 'foundation_toto_20261018/checkpoint'


def inputs(values, start):
    x = values[:start][-CONTEXT:]
    x = x[-(len(x) // 32) * 32:]
    return np.ascontiguousarray(x.T.astype(np.float32))


def forward(model, x, horizon):
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    target = torch.as_tensor(x[None], device='cuda')
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        p = model.forecast(dict(target=target, target_mask=torch.ones_like(target, dtype=torch.bool),
                                series_ids=torch.zeros(target.shape[:2], dtype=torch.long, device='cuda')),
                           horizon=horizon, decode_block_size=None, has_missing_values=False)
    a = p.float().cpu().numpy()
    if a.shape != (9, 1, 217, horizon) or not np.isfinite(a).all():
        raise RuntimeError('unexpected Toto output')
    return np.maximum(a[4, 0].T.astype(np.float64), 0.0)


def main():
    protocol = read_json(ROOT / 'protocol.json')
    if protocol['sources']['generate.py'] != sha(ROOT / 'generate.py'):
        raise SystemExit('generate.py changed after registration')
    for name, h in protocol['checkpoint'].items():
        if sha(CHECKPOINT / name) != h:
            raise SystemExit('checkpoint changed: ' + name)
    import torch
    from toto2 import Toto2Model
    if metadata.version('toto-2') != '2.0.0':
        raise SystemExit('toto-2 version changed')
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = Toto2Model.from_pretrained(CHECKPOINT, local_files_only=True, token=False).to('cuda').eval()
    data = Data()
    out = ROOT / 'runs/members'
    out.mkdir(parents=True, exist_ok=True)
    records = []
    start_time = time.monotonic()
    for o in ORIGINS:
        for j in LAGS:
            path = out / f'{o}_lag{j:02}.npy'
            if path.exists():
                raise SystemExit('member exists: ' + path.name)
            start = o - j
            x = inputs(data.values, start)
            altered = data.values.copy()
            altered[start:] = 1e12
            if not np.array_equal(x, inputs(altered, start)):
                raise RuntimeError('input reads rows at or after the member origin')
            full = forward(model, x, H + j)
            member = full[j:j + H]
            if j == 0 and o == ORIGINS[0]:
                if not np.array_equal(member, forward(model, x, H)[:H]):
                    raise RuntimeError('repeat forward differs')
            np.save(path, member)
            records.append(dict(origin=o, lag=j, member_origin=start, context=int(x.shape[1]), horizon=H + j,
                                sha256=sha(path), prefix_mutation_checked=True))
            print('MEMBER', o, j, x.shape[1], flush=True)
    write_json(ROOT / 'runs/members.json', dict(records=records, seconds=time.monotonic() - start_time,
                                                 versions={n: metadata.version(n) for n in ['torch', 'toto-2', 'numpy']},
                                                 gpu=torch.cuda.get_device_name(), deterministic=True, SDPA='MATH', TF32=False,
                                                 protocol_sha256=sha(ROOT / 'protocol.json')))
    print('DONE', len(records))


if __name__ == '__main__':
    main()
