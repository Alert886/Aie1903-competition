"""Final CPU weight-reload, prefix-invariance and per-origin acceptance audit."""
from tradeoff_predict import load,batch,neural
from support import *
import torch
import pandas as pd


def main():
    torch.set_num_threads(4);data=Data();origins=sorted(DEV+CONFIRM);pred={};reload=[]
    cfg=neural.Config(lookback=144)
    for o in origins:
        changed=Data();changed.values[o:]*=17
        left=batch(data,o,cfg,'cpu');right=batch(changed,o,cfg,'cpu')
        assert all(torch.equal(left[k],right[k]) for k in left)
        assert torch.equal(left['future_phase'][:,0],left['future_phase'][:,-1])
        run,_=load(o,'cpu');pred[o]=run()
        expected=np.load(ROOT/f'runs/tradeoff/seed42/{o}.npy')
        np.testing.assert_allclose(pred[o],expected,rtol=2e-4,atol=1)
        reload.append({'origin':o,'max_abs_difference':float(np.abs(pred[o]-expected).max())})
    scores=evaluate(pred,origins)
    assert scores['mean_ratio']<1 and all(f['wins']>=4 and f['worst_ratio']<=1.02 for f in scores['folds'])
    meta=read_json(ROOT/'runs/tradeoff_final/candidate.json');p=ROOT/'runs/tradeoff_final'/meta['file'];assert sha(p)==meta['sha256']
    f=pd.read_csv(p);assert f.shape==(289,218) and f.columns.tolist()==['timestamp',*data.columns]
    assert pd.DatetimeIndex(pd.to_datetime(f.timestamp)).as_unit('ns').equals(data.timestamps[1728:].as_unit('ns'))
    assert np.isfinite(f[data.columns]).all().all() and (f[data.columns]>=0).all().all()
    write_json(ROOT/'runs/verification_final.json',{'prefix_invariance_all_origins':True,'step289_phase':True,
        'candidate_schema_values_timestamps':True,'cpu_weight_reload_four_metrics_all_origins':True,
        'cpu_scores':scores,'reload':reload,'candidate_sha256':sha(p)})
    print('FINAL_AUDIT_PASS','gain',100*(1-scores['mean_ratio']),'wins',[f['wins'] for f in scores['folds']])


if __name__=='__main__':main()
