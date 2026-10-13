"""Same saved-weight prediction; assemble features directly in their final float32 array."""
import numpy as np
from scipy.ndimage import uniform_filter1d
import predict_balanced as implementation

def additional_dense(history,origin,base,p,past):
    log=np.log1p(history);lp=np.log1p(p)
    out=np.empty((*p.shape,base.shape[-1]+16),dtype=np.float32)
    k=base.shape[-1];out[...,:k]=base
    for size in [3,13,37]:
        out[...,k]=uniform_filter1d(lp,size=size,axis=0,mode='nearest')-lp;k+=1
    out[...,k]=np.gradient(lp,axis=0);k+=1
    for count in [36,144,288]:
        for q in np.quantile(log[-count:],[.1,.5,.9],axis=0):
            out[...,k]=q-lp;k+=1
    bias=np.zeros(217);spread=np.zeros(217);relative=np.zeros(217)
    if origin>288:
        times,pairs=implementation.matured(history,origin)
        pred=np.stack([past[pairs[t][0]][pairs[t][1]] for t in times]);truth=history[times]
        errors=np.log1p(truth)-np.log1p(pred)
        bias=np.median(errors,axis=0);spread=np.std(errors,axis=0)
        w=np.sqrt(1/np.maximum(truth,1));relative=(w*errors).sum(0)/w.sum(0)
    for value in [bias,spread,relative]:out[...,k]=value;k+=1
    assert k==out.shape[-1]
    return out

def main():
    # The base loader verifies every feature against the frozen original code.
    implementation.additional=additional_dense
    original_write=implementation.write_json
    def write_result(path,result):
        path=path.with_name(path.name.replace('balanced_','balanced_dense_',1))
        result['dense_feature_source_sha256']=implementation.sha(__file__)
        original_write(path,result)
    implementation.write_json=write_result
    implementation.main()

if __name__=='__main__':main()
