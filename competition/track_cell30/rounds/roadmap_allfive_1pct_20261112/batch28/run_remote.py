"""Capture frozen history representations, not new native forecast teachers."""
import frozen_core as core
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent

def encode(model,s):
    dest=HERE/'trained'/f'{s}_latent.npz'
    if dest.exists():
        assert core.sha(dest)==core.read(dest.with_suffix('.json'))['output_sha256'];return
    path=HERE/'inputs'/f'{s}.npz';meta=core.read(path.with_suffix('.json'))
    assert core.sha(path)==meta['input_sha256'] and core.sha(HERE/'PREDECLARED.json')==meta['plan_sha256']
    assert not meta['future_truth_present'] and not meta['new_sunday_access'] and meta['maximum_observation_original']==s-1
    with np.load(path,allow_pickle=False) as f:history=f['history'].copy()
    assert history.shape==(s-290,30);h,_,scale=core.predict128(model,[history[:,j].astype(np.float32) for j in range(30)])
    assert h.shape==(30,1280) and np.isfinite(h).all()
    np.savez_compressed(dest,h=h,prefix_sigma=scale)
    core.write(dest.with_suffix('.json'),{'origin':s,'history_rows':s-290,'output_sha256':core.sha(dest),
        'input_sha256':core.sha(path),'no_current_forecast_truth_used':True,'backbone_frozen':True,
        'native_forecast_discarded':True,'script_sha256':core.sha(Path(__file__))})
    print('HISTORY_ENCODED',s,'rows',s-290,flush=True)

def run(model,o):
    for s in (336,625,861,1150):
        if s<=o:encode(model,s)
    assert all(not p.requires_grad and p.grad is None for p in model._model.parameters())

if __name__=='__main__':
    try:
        core.run=run;core.main()
        report=core.read(HERE/'TERMINAL.json');report['new_small_head_training']=False;report['history_encodings_only']=True;core.write(HERE/'TERMINAL.json',report)
    except Exception as e:core.write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
