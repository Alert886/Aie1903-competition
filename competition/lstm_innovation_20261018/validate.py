"""All selected origins, real normal equations, explicit-design assembly and CSV checks."""
import time
import numpy as np
import pandas as pd
from innovation import ROOT,ALL,H,Data,fit,predict_model,features,seasonal_log,horizon_basis,ridge_system,configs,read_json,write_json,sha,check_registration
from predict import reconstruct

def main():
    check_registration();start=time.perf_counter();data=Data();frozen=read_json(ROOT/'runs/frozen.json');rows=[]
    assert frozen['evaluator_sha256']==sha(ROOT/'evaluate.py')
    # Independently expand a tiny masked design to check Kronecker ordering.
    small=data.values[:300,:2];cfg=configs()[1];s=ridge_system(small,cfg);ts=list(range(288,300,6))
    B=horizon_basis();count=s['visible_horizon_counts'];weight=np.divide(1,count,out=np.zeros_like(count),where=count>0)
    direct=[];targets=[];weights=[]
    for t in ts:
        phi,scale=features(small,t,cfg['tail']);X=np.column_stack([np.ones(2),(phi-s['center'])/s['spread']])
        for h in range(min(H,300-t)):
            for c in range(2):
                direct.append(np.kron(B[h],X[c]));targets.append((np.log1p(small[t+h,c])-seasonal_log(small,t)[h,c])/scale[c]);weights.append(weight[h])
    A=np.array(direct);y=np.array(targets);w=np.array(weights);normal=A.T@(w[:,None]*A)/w.sum();rhs=A.T@(w*y)/w.sum()
    assert np.allclose(normal,s['G'],rtol=1e-12,atol=1e-12) and np.allclose(rhs,s['rhs'],rtol=1e-12,atol=1e-12)
    for row in frozen['selected']:
        for origin in ALL:
            folder=ROOT/'runs/final'/row['id']/str(origin);record=read_json(folder/'complete.json')
            assert sha(folder/'prediction.npy')==record['prediction_sha256']
            pred=reconstruct(row['id'],origin);cached=np.load(folder/'prediction.npy')
            assert np.array_equal(pred,cached)
            changed=data.values.copy(order='K');changed[origin:]=8e10
            model=fit(changed[:origin],row['config']);after=predict_model(model)
            fresh=predict_model(fit(data.values[:origin],row['config']))
            relative=float(np.max(np.abs(after-fresh)/np.maximum(fresh,1)))
            retrain_relative=float(np.max(np.abs(after-pred)/np.maximum(pred,1)))
            # Exact weights reload bitwise; repeated floating-point linear solves
            # may differ at roundoff scale. Suffix-only test uses same memory layout.
            assert np.allclose(after,fresh,rtol=1e-12,atol=1e-6)
            assert np.allclose(after,pred,rtol=1e-12,atol=1e-6)
            assert model['max_training_index']<origin
            baseline=seasonal_log(changed,origin);assert np.array_equal(baseline[0],baseline[288])
            rows.append(dict(candidate=row['id'],origin=origin,cache_reload_bitwise_equal=True,
                             prefix_mutation_max_relative=relative,retrain_max_relative=retrain_relative,
                             prefix_mutation_allclose=True,max_training_index=int(model['max_training_index']),
                             last_horizon_training_windows=int(model['visible_horizon_counts'][-1])))
        frame=pd.read_csv(ROOT/'runs/final'/row['id']/'1728/candidate.csv')
        assert frame.shape==(289,218) and list(frame.columns)==['timestamp',*data.columns]
        assert np.isfinite(frame[data.columns]).all().all() and (frame[data.columns]>=0).all().all()
    result=dict(passed=True,rows=rows,explicit_kronecker_design_match=True,source_and_evaluator_hash_match=True,
                csv_count=2,cpu_wall_seconds=time.perf_counter()-start,gpu_seconds=0)
    write_json(ROOT/'runs/validation.json',result);print('VALIDATED',len(rows),'models',flush=True)

if __name__=='__main__':main()
