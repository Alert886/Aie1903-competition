"""Load only frozen native point forecasts; CONF access requires a nonempty freeze."""
from pathlib import Path
import sys,json
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'innovation_20261018'));import common as c
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def guard():
    p=read(ROOT/'protocol.json');r=read(ROOT/'source_registration.json');assert p['data']==c.Data().fingerprint and r['protocol_sha256']==c.sha(ROOT/'protocol.json')
    for group in [p['source_sha256'],p['development_input_sha256'],r['source_sha256']]:
        for path,h in group.items():assert c.sha(P/path)==h,path
    return p,r
def expert(structure,o):
    if o in c.DEV:path=P/'foundation_sundial_20261018/runs/forecasts'/structure/f'{o}.npy'
    else:
        f=read(ROOT/'runs/frozen.json');assert f['selected'] and structure in {r['structure'] for r in f['selected']};path=ROOT/'runs/forecasts'/structure/f'{o}.npy'
    m=read(path.with_suffix('.json'));assert c.sha(path)==m['sha256']
    if o in c.DEV:
        source=P/'foundation_sundial_20261018';assert m['protocol_sha256']==c.sha(source/'protocol.json') and m['source_registration_sha256']==c.sha(source/'source_registration.json') and m['pooled_samples']==384 and m['project_draws_before_aggregation']
    else:assert m['protocol_sha256']==c.sha(ROOT/'protocol.json') and m['frozen_sha256']==c.sha(ROOT/'runs/frozen.json')
    q=np.load(path,allow_pickle=False);assert q.shape==(289,217) and np.isfinite(q).all() and (q>=0).all();return q
