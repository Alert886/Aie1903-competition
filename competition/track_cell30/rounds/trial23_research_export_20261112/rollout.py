"""Forecast in native patches, reconstructing aligned raw contexts at each step."""

import numpy as np

LEVELS=np.array([.01,.05,.1,.2,.25,.3,.4,.5,.6,.7,.75,.8,.9,.95,.99])


def aligned_forecast(model,history,native_raw,native_mean):
    contexts=[history[:,i].astype(np.float32) for i in range(30)]
    quantiles=[];means=[];trace={};rows=[]
    observed=len(history)
    for stage in range(3):
        length=observed+128*stage
        assert all(len(c)==length for c in contexts)
        coarse,fine=zip(*[model.build_multi_resolution(c,agg_factor=60) for c in contexts])
        coarse=np.stack(coarse);fine=np.stack(fine)
        assert coarse.shape==(30,length//60) and fine.shape==(30,min(length,512))
        for i,c in enumerate(contexts):
            np.testing.assert_array_equal(coarse[i],c[length%60:].reshape(-1,60).mean(axis=1,dtype=np.float32))
            np.testing.assert_array_equal(fine[i],c[-512:])
        trace[f"coarse_{stage}"]=coarse;trace[f"fine_{stage}"]=fine
        rows.append({"stage":stage,"observed_rows":observed,"generated_rows":128*stage,
            "context_rows":length,"coarse_rows":coarse.shape[1],"fine_rows":fine.shape[1],
            "coarse_start_index":length%60,"coarse_end_exclusive":length,
            "fine_end_exclusive":length,"native_inferred_endpoint_lag":128*stage%60})
        result=model.forecast(contexts,horizon_len=128,batch_size=8,restrict_quantiles=False)
        raw=np.stack([np.stack([f["quantiles"][str(float(q))] for q in LEVELS]) for f in result],axis=-1)
        mean=np.stack([f["mean"] for f in result],axis=-1)
        assert raw.shape==(15,128,30) and mean.shape==(128,30)
        assert np.isfinite(raw).all() and np.isfinite(mean).all()
        if stage==0:
            np.testing.assert_array_equal(raw,native_raw[:,:128])
            np.testing.assert_array_equal(mean,native_mean[:128])
        quantiles.append(raw);means.append(mean)
        if stage<2:
            contexts=[np.concatenate([c,mean[:,i].astype(np.float32)]) for i,c in enumerate(contexts)]
    return np.concatenate(quantiles,axis=1)[:,:289],np.concatenate(means,axis=0)[:289],trace,rows
