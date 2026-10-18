"""Causal coarse-resolution Toto inputs and bounded within-block reconciliation."""
from pathlib import Path
import os, sys, json, hashlib
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
sys.dont_write_bytecode = True
import numpy as np
ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / 'innovation_20261018'))
import common as c
G = P / 'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'
SMALL = P / 'foundation_toto_20261018/runs_v2/forecasts/raw_joint_c576'
TOL = 1e-8
EXCLUDES = [None, 0, 1, 2, 3, 4]

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, value):
    path = Path(path)
    assert not path.exists(), str(path)
    c.write_json(path, value)

def configs():
    return [dict(name=f'{t}_k{k}', transform=t, block=k)
            for k in [3, 6, 12] for t in ['raw', 'asinh']] + [
                dict(name='raw_fullprefix_control', transform='raw', block=1)]

def array(folder, origin):
    a = np.load(folder / f'{origin}.npy', allow_pickle=False).astype(np.float64)
    assert a.shape == (289, 217) and np.isfinite(a).all() and (a >= 0).all()
    return a

def inputs(values, origin, config):
    """Each block ends before origin; phases are relative to the actual origin."""
    past = np.ascontiguousarray(values[:origin], dtype=np.float64)
    assert len(past) == origin and past.shape[1] == 217
    assert np.isfinite(past).all() and (past >= 0).all()
    k = config['block']
    assert k in [1, 3, 6, 12]
    n = (origin // k) // 32 * 32
    assert n >= 32
    start = origin - n * k
    coarse = past[start:origin].reshape(n, k, 217).mean(axis=1)
    scale = np.maximum(past.mean(axis=0), 1.)
    transformed = coarse if config['transform'] == 'raw' else np.arcsinh(coarse / scale)
    assert config['transform'] in ['raw', 'asinh']
    x = np.ascontiguousarray(transformed.T, dtype=np.float32)
    assert np.isfinite(x).all()
    index = dict(origin=origin, first_visible_index=start, last_visible_index=origin-1,
                 coarse_context=n, fine_context=n*k, coarse_horizon=288//k,
                 phase_origin=origin, input_shape=list(x.shape),
                 input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                 scale_sha256=hashlib.sha256(scale.tobytes()).hexdigest())
    return x, scale, index

def restore_median(native, scale, config):
    """Native 9 quantiles x 217 cells x coarse horizon; no tail clipping."""
    n = 288 // config['block']
    assert native.shape == (9, 217, n) and np.isfinite(native).all()
    point = np.ascontiguousarray(native[4].T, dtype=np.float64)
    with np.errstate(over='raise', invalid='raise'):
        if config['transform'] == 'asinh':
            point = np.sinh(point) * scale
        point = np.maximum(point, 0.)
    assert point.shape == (n, 217) and np.isfinite(point).all()
    return point

def direction(anchor, coarse, block):
    """Preserve fine shape, cap each coarse correction to +/-50%, leave h289."""
    assert anchor.shape == (289, 217) and np.isfinite(anchor).all() and (anchor >= 0).all()
    assert block in [1, 3, 6, 12] and coarse.shape == (288//block, 217)
    assert np.isfinite(coarse).all() and (coarse >= 0).all()
    fine = anchor[:288].reshape(-1, block, 217)
    mean = fine.mean(axis=1)
    ratio = np.ones_like(mean)
    np.divide(coarse, mean, out=ratio, where=mean > 0)
    ratio = np.clip(ratio, .5, 1.5)
    d = np.zeros_like(anchor)
    d[:288] = (fine * (ratio[:, None, :] - 1.)).reshape(288, 217)
    assert np.array_equal(d[288], np.zeros(217))
    assert np.isfinite(d).all()
    return d

def guard(checkpoint=False):
    protocol = read(ROOT / 'protocol.json')
    reg = read(ROOT / 'source_registration.json')
    assert reg['protocol_sha256'] == c.sha(ROOT / 'protocol.json')
    assert protocol['data'] == c.Data().fingerprint
    for field in ['source_sha256', 'development_input_sha256']:
        for name, digest in reg[field].items():
            assert c.sha(P/name) == digest, name
    if checkpoint:
        for name, digest in protocol['checkpoint']['files'].items():
            assert c.sha(P/protocol['checkpoint']['local_directory']/name) == digest, name
    return protocol, reg

def release():
    f = read(ROOT/'runs/frozen.json')
    r = read(ROOT/'confirmation_release.json')
    assert f['selected'] and r['parent_authorized'] is True
    assert r['frozen_sha256'] == c.sha(ROOT/'runs/frozen.json')
    assert f['protocol_sha256'] == c.sha(ROOT/'protocol.json')
    assert f['source_registration_sha256'] == c.sha(ROOT/'source_registration.json')
    return f

def expert(name, origin):
    if origin not in c.DEV:
        release()
    if name == 'raw5_control':
        path = SMALL/f'{origin}.npy'
        meta = read(path.with_suffix('.json'))
        assert meta['sha256'] == c.sha(path)
        assert meta['protocol_sha256'] == c.sha(P/'foundation_toto_20261018/protocol_v2.json')
        a = np.load(path, allow_pickle=False)
        assert a.shape == (217, 9, 289) and np.isfinite(a).all() and (a >= 0).all()
        return a[:, 4, :288].T.astype(np.float64), 1
    config = next(v for v in configs() if v['name'] == name)
    path = ROOT/'runs/forecasts'/name/f'{origin}.npy'
    meta = read(path.with_suffix('.json'))
    assert meta['sha256'] == c.sha(path)
    assert meta['protocol_sha256'] == c.sha(ROOT/'protocol.json')
    assert meta['source_registration_sha256'] == c.sha(ROOT/'source_registration.json')
    assert meta['native_sha256'] == c.sha(P/meta['native_path'])
    a = np.load(path, allow_pickle=False)
    assert a.shape == (288//config['block'], 217) and np.isfinite(a).all() and (a >= 0).all()
    return a, config['block']

def design(origin, name, calibration=False):
    anchor = array(G, origin)
    if calibration:
        return anchor, anchor[..., None]
    point, block = expert(name, origin)
    return anchor, np.stack([direction(anchor, point, block), anchor], axis=-1)
