import sys,hashlib,ast
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch07'))
import visible_training as visible
import signed_teacher as prior
from common import ROOT,read,write
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def h(s):
    path=HERE.parent/'batch28/trained'/f'{s}_latent.npz';meta=read(path.with_suffix('.json'));assert sha(path)==meta['output_sha256']
    with np.load(path,allow_pickle=False) as f:return f['h'].copy()
def bank(s,rows,frame):
    p=prior.t.load_base(s);x=prior.t.features(s,frame)['native21'];y=np.zeros_like(p);w=np.zeros_like(p);labels=np.full(p.shape,-1,int)
    ys=prior.t.truth(s,frame)[rows];y[rows]=ys;w[rows]=1;labels[rows]=np.repeat((s+np.array(rows))[:,None],30,axis=1)
    return {'x':x.transpose(1,0,2),'p':p.T,'y':y.T,'weight':w.T,'labels':labels.T,'h':h(s),'source':np.full(30,s)}
def main():
    source=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv';assert sha(source)=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    text=(HERE.parent/'batch26/run_remote.py').read_text(encoding='utf-8');node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='risks')
    fn=ast.get_source_segment(text,node);(HERE/'risk_reference.py').write_text('import torch\n\n'+fn+'\n',encoding='utf-8')
    for o in (861,1150):
        path=HERE/'inputs'/f'{o}.npz'
        if path.exists():raise FileExistsError(path)
        groups=visible.visible_rows(o);last=max(groups);training={s:rows for s,rows in groups.items() if s!=last};assert training
        items=[bank(s,rows,frame) for s,rows in training.items()];arrays={'train_'+k:np.concatenate([item[k] for item in items]) for k in items[0]}
        arrays.update({'validation_'+k:v for k,v in bank(last,groups[last],frame).items()})
        arrays.update(query_x=prior.t.features(o,frame)['native21'].transpose(1,0,2),query_p=prior.t.load_base(o).T,query_h=h(o))
        assert arrays['train_labels'].max()<arrays['validation_labels'][arrays['validation_labels']>=0].min() and arrays['validation_labels'].max()==o-1
        path.parent.mkdir(exist_ok=True);np.savez_compressed(path,**arrays)
        refs={str(s):sha(HERE.parent/'batch28/trained'/f'{s}_latent.npz') for s in list(groups)+[o]}
        write(path.with_suffix('.json'),{'origin':o,'input_sha256':sha(path),'plan_sha256':sha(HERE/'PREDECLARED.json'),
            'risk_function_sha256':sha(HERE/'risk_reference.py'),'source26_risk_function_exact':True,
            'train_source_origins':list(training),'validation_source_origin':last,'maximum_observation_original':o-1,
            'current_forecast_truth_present':False,'no_new_sunday_access':True,'legacy_parent_inheritance':True,'latent_refs':refs})
    print('Packed source-risk contexts; latest origin fully held out, no1439/head retraining yet.')
if __name__=='__main__':main()
