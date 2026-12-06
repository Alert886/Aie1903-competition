"""Read-only replay or first audit receipt for the two rejected fixed controls."""
import argparse
import numpy as np
import continuation as c
e=c.e;R=c.R;P=c.P

def main(check=False):
    protocol=c.guard();dev=e.read(R/'development.json');f=e.read(R/'frozen.json');a=e.values()
    assert len(dev['rows'])==2 and f['selected']==[] and f['development_sha256']==e.sha(R/'development.json')
    replays={s:{} for s in c.STEPS}
    for o in e.DEV:
        p=e.load_ref(c.G,o)
        for step in c.STEPS:
            p=c.step(a[:o],o,p,protocol['formula']);replays[step][o]=p
    for row in dev['rows']:
        pp=replays[row['total_steps']]
        for o,p in pp.items():
            r=row['predictions'][str(o)];assert e.sha(P/r['path'])==r['sha256'];assert np.array_equal(p,np.load(P/r['path']))
        for key,folder in [('current',c.G),('target',e.B)]:
            actual=e.score([a[o:o+289] for o in e.DEV],[pp[o] for o in e.DEV],[e.load_ref(folder,o) for o in e.DEV]);assert actual==row[key]
        assert row['eligible'] is False and row['current']['metric_wins']<4
    result=dict(passed=True,replays=6,exact_predictions=True,frozen_sha256=e.sha(R/'frozen.json'),CONF_read=False,GPU_seconds=0)
    if check:assert e.read(R/'audit_result.json')==result
    else:e.write(R/'audit_result.json',result)
    print('CONTINUATION_AUDIT_PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');main(p.parse_args().check)
