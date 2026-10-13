"""Read-only artifact checks plus independent CPU checkpoint reconstruction."""
import numpy as np
import pandas as pd
import importlib.util
from midband import ROOT,Data,write_json,sha
# Imported prior model definitions prepend their own directory to sys.path.
# Resolve this round's entry point explicitly, not another round's predict.py.
spec=importlib.util.spec_from_file_location('midband_prediction',ROOT/'predict.py')
prediction_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(prediction_module)
predict=prediction_module.predict


def main():
    data=Data();checks=[]
    for base in ['final','matched_control']:
        for p in sorted((ROOT/'runs'/base).glob('*/*/candidate.csv')):
            frame=pd.read_csv(p)
            assert frame.shape==(289,218) and list(frame.columns)==['timestamp']+list(data.columns)
            np.testing.assert_array_equal(pd.to_datetime(frame.timestamp).values,pd.to_datetime(data.timestamps[1728:]).values)
            values=frame.iloc[:,1:].to_numpy()
            assert np.isfinite(values).all() and (values>=0).all()
            np.testing.assert_allclose(values,np.load(p.with_name('1728.npy')),rtol=1e-6,atol=.01)
            checks.append({'path':str(p.relative_to(ROOT)).replace('\\','/'),'sha256':sha(p),'shape':list(frame.shape)})
    rebuilt=predict(1728,'cpu','all')
    cached=np.load(ROOT/'runs/final/ensemble/equal_average/1728.npy')
    np.testing.assert_allclose(rebuilt,cached,rtol=2e-5,atol=1.)
    frame=pd.DataFrame(rebuilt,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:].astype(str))
    target=ROOT/'runs/reconstructed_cpu.csv'
    assert not target.exists(),'Preserve previous verification output'
    frame.to_csv(target,index=False)
    result={'csv_checks':checks,'checkpoint_cpu_reconstruction':True,
            'absolute_max_difference':float(abs(rebuilt-cached).max()),
            'relative_max_difference':float((abs(rebuilt-cached)/np.maximum(cached,1)).max()),
            'rtol':2e-5,'atol':1.,'csv_sha256':sha(target)}
    write_json(ROOT/'runs/cpu_export_validation.json',result)
    print('Validated',len(checks),'CSVs and independently reconstructed nine-network CPU prediction.',result['absolute_max_difference'])


if __name__=='__main__':main()
