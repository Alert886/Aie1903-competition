"""Temporary synthetic end-to-end orchestration check; no real audit scores are computed."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tempfile
import numpy as np
from dataclasses import replace
from research import common as c, experiment as e
from research.model import Config
from research import report as r
from research.train import train as real_train

def main():
    data=c.Data()
    time=np.arange(1728)[:,None]; cell=np.arange(217)[None,:]
    data.values=1.2e6+cell*1000+time*80+2e5*np.sin(time*2*np.pi/288)+np.random.default_rng(2026).normal(0,10000,(1728,217))
    data.fingerprint={'synthetic_integration_only':True,'seed':2026}
    with tempfile.TemporaryDirectory(prefix='aie1903_research_check_') as tmp:
        root=Path(tmp).resolve()
        assert root.is_relative_to(Path(tempfile.gettempdir()).resolve())
        out=root/'new'; old=root/'old'; ref=old/'runs/main/reference'; ref.mkdir(parents=True)
        c.REFERENCE=e.REFERENCE=r.REFERENCE=ref
        e.BASE=r.BASE=old
        c.BUDGET=e.BUDGET=r.BUDGET=root/'budget.json'
        c.write_json(old/'runs/main/candidates.json',[])
        c.write_json(old/'runs/main/screening.json',[])
        c.write_json(old/'runs/main/extended.json',[])
        for origin in [*c.DEV,c.AUDIT,c.FINAL]:
            for name in ['fusion','chronos','timesfm']:
                np.save(ref/f'{name}_{origin}.npy',c.seasonal(data.values,origin)*.98)
        c.write_json(ref/'manifest.json',{'data':data.fingerprint,'files':{p.name:c.sha(p) for p in ref.glob('*.npy')}})
        c.write_json(ref/'benchmark.json',{'fusion':{'median_seconds':1.}})
        configs=[Config(name='tiny_a',hidden=8,layers=1,batch_size=4),Config(name='tiny_b',hidden=8,layers=1,batch_size=4,loss='huber')]
        e.matrix=lambda:configs
        def small_train(data,cfg,origin,out,device,epochs,budget=None,fixed=False,max_batches=None):
            return real_train(data,cfg,origin,out,device,min(epochs,2),budget,fixed,max_batches=1)
        e.train=small_train
        e.search(data,out,'cpu'); e.stability(data,out,'cpu'); e.freeze(data,out)
        e.final(data,out,'cpu')
        audit_hash=c.sha(out/'audit.json'); e.final(data,out,'cpu')
        assert audit_hash==c.sha(out/'audit.json')
        r.build(data,out)
        assert (out/'reports/report.html').exists()
        candidate=np.load(out/'frozen_prediction_1728.npy')
        assert candidate.shape==(289,217) and np.isfinite(candidate).all() and (candidate>=0).all()
        assert not c.read_json(out/'candidate_manifest.json')['submitted']
        frozen=c.read_json(out/'frozen.json'); assert not frozen['audit_used_for_selection']
        with (out/'screening.json').open('a') as stream: stream.write(' ')
        try: e.verify(data,out)
        except ValueError: pass
        else: raise AssertionError('Evidence mutation was accepted')
        print('SYNTHETIC END-TO-END CHECK PASSED',flush=True)

if __name__=='__main__': main()
