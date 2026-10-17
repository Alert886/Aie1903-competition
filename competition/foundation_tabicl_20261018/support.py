"""Bound native points and source checks; no network or scoring side effects."""
from pathlib import Path
import sys,json
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'innovation_20261018'));import common as c
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def guard():
    p=read(ROOT/'protocol.json');r=read(ROOT/'source_registration.json');assert r['protocol_sha256']==c.sha(ROOT/'protocol.json') and p['data']==c.Data().fingerprint
    for path,digest in r['source_sha256'].items():assert c.sha(P/path)==digest,path
    return p
def expert(structure,origin):
    path=ROOT/'runs/forecasts'/structure/f'{origin}.npy';meta=read(path.with_suffix('.json'))
    assert meta['sha256']==c.sha(path) and meta['protocol_sha256']==c.sha(ROOT/'protocol.json') and meta['source_registration_sha256']==c.sha(ROOT/'source_registration.json')
    if origin not in c.DEV:
        f=read(ROOT/'runs/frozen.json');assert f['selected']
    a=np.load(path,allow_pickle=False);assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all();return a
