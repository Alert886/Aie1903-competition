import frozen_core as core
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent

def run(model,o):
    path=HERE/'inputs'/f'{o}.npz';meta=core.read(path.with_suffix('.json'))
    assert core.sha(path)==meta['input_sha256'] and core.sha(HERE/'PREDECLARED.json')==meta['plan_sha256']
    assert not meta['future_truth_present'] and meta['no_new_sunday_access'] and meta['maximum_observation_original']==o-1
    start=core.time.perf_counter();packed={};traces={}
    with np.load(path,allow_pickle=False) as f:
        np.testing.assert_array_equal(f['context_label_rows'],np.arange(336,o))
        for arm in ('relative',):
            history=f[f'{arm}_history'].copy();assert history.shape==(o-336,30) and np.isfinite(history).all()
            raw,trace=core.rollout(model,history)
            packed[f'{arm}_mean']=raw[...,0].T;packed[f'{arm}_quantiles']=raw[...,1:].transpose(2,1,0)
            traces.update({arm+'_'+k:v for k,v in trace.items()});print('ERROR_STREAM_FORECAST',o,arm,flush=True)
    packed['levels']=core.LEVELS;dest=HERE/'trained'/f'{o}.npz'
    if dest.exists():raise FileExistsError(dest)
    np.savez_compressed(dest,**packed);np.savez_compressed(HERE/'trained'/f'{o}_trace.npz',**traces)
    assert all(not p.requires_grad and p.grad is None for p in model._model.parameters())
    core.write(dest.with_suffix('.json'),{'origin':o,'input_sha256':core.sha(path),'output_sha256':core.sha(dest),
        'script_sha256':core.sha(Path(__file__)),'seconds':core.time.perf_counter()-start,'backbone_frozen':True,
        'new_head_training':False,'no_current_forecast_truth_used':True})

if __name__=='__main__':
    try:
        core.run=run;core.main();report=core.read(HERE/'TERMINAL.json');report['new_small_head_training']=False;core.write(HERE/'TERMINAL.json',report)
    except Exception as e:core.write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
