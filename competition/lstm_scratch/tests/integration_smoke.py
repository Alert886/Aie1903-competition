"""CPU-only orchestration test with explicitly synthetic reference and one-batch fits.

Nothing produced here is a model-quality result; all outputs live in a temporary directory.
"""
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from lstm_lab.core import Data,DEV,AUDIT,FINAL,sha,seasonal,write_json,read_json
from lstm_lab.model import Config
from lstm_lab import engine,experiment
from lstm_lab.report import build

def main():
    data=Data(); actual_train=engine.train
    def one_batch(data,cfg,origin,out,device='cpu',epochs=1,**kwargs):
        return actual_train(data,cfg,origin,out,'cpu',epochs=1,max_batches=1,**kwargs)
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'experiment'; ref=out/'reference'; ref.mkdir(parents=True)
        for o in [*DEV,AUDIT,FINAL]: np.save(ref/f'fusion_{o}.npy',seasonal(data.values,o))
        write_json(ref/'manifest.json',{'data':data.fingerprint,'horizon':289,'purpose':'TEST ONLY: seasonal stand-in, not foundation models',
                                       'files':{p.name:sha(p) for p in ref.glob('*.npy')}})
        configs=[Config(model=m,lookback=144,hidden=8,batch_size=8) for m in ['basic','enhanced']]
        with patch.object(experiment,'grid',return_value=iter(configs)),patch.object(experiment,'train',side_effect=one_batch):
            experiment.search(data,out,ref,'cpu')
            experiment.stability(data,out,ref,'cpu')
            experiment.freeze(data,out,ref)
            experiment.final_stage(data,out,ref,'cpu')
            audit_hash=sha(out/'audit.json')
            experiment.final_stage(data,out,ref,'cpu')
            assert sha(out/'audit.json')==audit_hash
        status=build(out)
        assert status['audit_complete'] and status['candidate_exists']
        assert read_json(out/'candidate_manifest.json')['submitted'] is False
        print('INTEGRATION_SMOKE_PASS: search, extend, loss, seeds, ablations, freeze, one-shot audit, final CSV, benchmark, report')

if __name__=='__main__': main()
