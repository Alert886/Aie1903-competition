"""CPU checkpoint reconstruction and all CSV validation."""
import numpy as np
import pandas as pd
from shapelevel import ROOT,Data,write_json,sha
from predict_shape import predict
from evaluate_shape import frozen
data=Data();checks=[];recon=[]
for base in ['final','matched_control']:
    for p in (ROOT/'runs'/base).glob('*/*/candidate.csv'):
        f=pd.read_csv(p);assert f.shape==(289,218) and list(f.columns)==['timestamp']+list(data.columns)
        np.testing.assert_array_equal(pd.to_datetime(f.timestamp).values,pd.to_datetime(data.timestamps[1728:]).values)
        values=f.iloc[:,1:].to_numpy();assert np.isfinite(values).all() and (values>=0).all()
        np.testing.assert_allclose(values,np.load(p.with_name('1728.npy')),rtol=1e-6,atol=.01)
        checks.append({'path':str(p.relative_to(ROOT)).replace('\\','/'),'sha256':sha(p)})
for row in frozen()['selected']:
    p=predict(row['id'],device='cpu');expected=np.load(ROOT/f'runs/final/{row["id"]}/equal_average/1728.npy')
    np.testing.assert_allclose(p,expected,rtol=2e-5,atol=1)
    f=pd.DataFrame(p,columns=data.columns);f.insert(0,'timestamp',data.timestamps[1728:].astype(str))
    target=ROOT/f'runs/reconstructed_{row["id"]}_cpu.csv';assert not target.exists();f.to_csv(target,index=False)
    recon.append({'id':row['id'],'max_absolute_difference':float(abs(p-expected).max()),'max_relative_difference':float((abs(p-expected)/np.maximum(expected,1)).max()),'sha256':sha(target)})
write_json(ROOT/'runs/cpu_validation.json',{'csv_checks':checks,'reconstruction':recon,'rtol':2e-5,'atol':1.});print('Validated',len(checks),'CSVs and reconstructed two candidates from CPU weights.')
