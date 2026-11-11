import sys,shutil,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch01'))
from common import read,write
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norms(y,p):
    error=abs(y-p);values=[float(error.mean()),float(np.sqrt(np.mean(error**2)))]
    for mask in (y>0,y>=3e5,y>=1e6):
        assert mask.any();values.append(float(np.mean(error[mask]/y[mask])))
    return np.maximum(values,[1,1,1e-6,1e-6,1e-6]).tolist()
def main():
    for o in (861,1150):
        source=HERE.parent/'batch33/inputs'/f'{o}.npz';meta=read(source.with_suffix('.json'));assert sha(source)==meta['input_sha256']
        path=HERE/'inputs'/f'{o}.npz'
        if path.exists():raise FileExistsError(path)
        path.parent.mkdir(exist_ok=True);shutil.copyfile(source,path)
        with np.load(path,allow_pickle=False) as f:
            h=f['history'];assert h.shape==(o-290,217);target=norms(h[288:,:30],h[:-288,:30]);aux=norms(h[288:,30:],h[:-288,30:])
        write(path.with_suffix('.json'),{'origin':o,'max_observation_original':o-1,'input_sha256':sha(path),'plan_sha256':sha(HERE/'PREDECLARED.json'),
            'current_forecast_truth_present':False,'no_new_sunday_access':True,'target_normalizers':target,'aux_normalizers':aux,
            'normalizer_source':'only visible weekday lag288 seasonal-naive errors, separategroups; percentagesasfractions','normalizer_last_label_original':o-1})
    shutil.copyfile(HERE.parent/'batch33/source_reference.json',HERE/'source_reference.json')
    print('Prepared two strictlyweekday LoRA prefixes, causaltarget/auxnormalizers, no1439.')
if __name__=='__main__':main()
