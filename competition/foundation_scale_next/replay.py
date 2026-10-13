"""Independent process reload and replay of the frozen transformed expert."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import scale as s
from chronos import Chronos2Pipeline

def main():
    reg=s.b.read(s.ROOT/'protocol.json');assert reg['source_sha256']==s.b.sha(s.ROOT/'scale.py')
    frozen=s.b.read(s.ROOT/'runs/frozen.json');assert frozen['protocol_sha256']==s.b.sha(s.ROOT/'protocol.json')
    assert {(r['variant']['transform'],r['variant']['context'],r['variant']['quantile']) for r in frozen['selected']}=={('asinh',288,.35)}
    for n in ['config.json','model.safetensors']:assert s.b.sha(s.ROOT/'checkpoint'/n)==reg['checkpoint']['files'][n]
    start=time.perf_counter();torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
    pipe=Chronos2Pipeline.from_pretrained(str(s.ROOT/'checkpoint'),device_map='cuda',local_files_only=True)
    data=s.b.Data();rows=[]
    for o in [576,1008,1728]:
        begin,values,scales=s.transform_prefix(data,o,'asinh',288);parts=[]
        for first in range(0,217,32):
            cols=data.columns[first:first+32];past=[];future=[]
            for c,col in enumerate(cols,first):
                past.append(pd.DataFrame({'id':col,'timestamp':data.timestamps[begin:o],'target':values[:,c],'sin_tod':data.clock[begin:o,0],'cos_tod':data.clock[begin:o,1]}))
                future.append(pd.DataFrame({'id':col,'timestamp':data.timestamps[o:o+289],'sin_tod':data.clock[o:o+289,0],'cos_tod':data.clock[o:o+289,1]}))
            pred=pipe.predict_df(pd.concat(past),future_df=pd.concat(future),prediction_length=289,quantile_levels=[.35,.45,.55],
                id_column='id',timestamp_column='timestamp',target='target',context_length=288,batch_size=96,cross_learning=False)
            key='0.35' if '0.35' in pred else .35
            a=pred.pivot(index='timestamp',columns='id',values=key).reindex(index=data.timestamps[o:o+289],columns=cols).to_numpy(dtype='float64')
            parts.append(s.inverse(a,'asinh',scales[first:first+len(cols)]))
        raw=np.concatenate(parts,axis=1);saved=np.load(s.ROOT/f'runs/raw/asinh_c288_q35/{o}.npy')
        np.testing.assert_allclose(raw,saved,rtol=1e-6,atol=1e-4)
        rows.append(dict(origin=o,raw_max_absolute=float(abs(raw-saved).max()),raw_max_relative=float((abs(raw-saved)/np.maximum(saved,1)).max())))
        for recipe in frozen['selected']:
            base,d=s.design(recipe['variant'],o);candidate=np.maximum(base+d@np.array(recipe['coefficients']),0)
            np.testing.assert_array_equal(candidate,np.load(s.ROOT/f"runs/final/{recipe['name']}/{o}.npy"))
    torch.cuda.synchronize();s.b.write(s.ROOT/'runs/replay.json',dict(rows=rows,seconds=time.perf_counter()-start,source_sha256=s.b.sha(__file__),weights_reloaded=True,
        current_base='Verified saved current predictions; frozen combination reconstructed exactly',frozen_sha256=s.b.sha(s.ROOT/'runs/frozen.json')))
    print('REPLAY_OK',rows,flush=True)

if __name__=='__main__':main()
