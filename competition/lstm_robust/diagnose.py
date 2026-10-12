from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'lstm_hybrid'))
from blend import Data,arrays,METRICS,metrics,sha,write_json

def main():
    data=Data();out=ROOT/'runs/diagnostics';out.mkdir(parents=True,exist_ok=True)
    sources={};inputs={}
    for name,project in [('v3','lstm_refinement'),('v4','lstm_round4')]:
        f,sources[name],provenance=arrays(ROOT.parent/project,data);inputs.update(provenance)
    for origin in [1439,1728]:
        folder=ROOT.parent/'lstm_round4/runs/main/final_models'/str(origin)
        for label,indices in [('v4_log',[0,1,2]),('v4_sqrt',[3,4,5])]:
            sources.setdefault(label,{})[origin]=np.mean([np.load(folder/str(i)/'prediction.npy') for i in indices],axis=0)
    rows=[];contributions=[];effort=[]
    for origin in [720,864,1008,1439]:
        truth=data.values[origin:origin+289]
        volume=np.digitize(truth,[1e5,3e5,1e6,3e6])
        train_scale=np.median(data.values[:origin],axis=0)
        scale_group=pd.qcut(train_scale,4,labels=False,duplicates='drop')
        hour=data.timestamps[origin:origin+289].hour.to_numpy()
        masks={'all':np.ones_like(truth,dtype=bool)}
        masks.update({f'true_volume_{i}':volume==i for i in range(5)})
        masks.update({f'train_cell_scale_q{i}':np.broadcast_to(scale_group==i,truth.shape) for i in range(4)})
        masks.update({f'horizon_{i}':np.broadcast_to((np.arange(289)//97==i)[:,None],truth.shape) for i in range(3)})
        masks.update({f'clock_{start:02}_{start+6:02}':np.broadcast_to(((hour>=start)&(hour<start+6))[:,None],truth.shape) for start in [0,6,12,18]})
        for name,preds in sources.items():
            if origin not in preds:continue
            pred=preds[origin]
            for group,mask in masks.items():
                if not mask.any():continue
                t=truth[mask];p=pred[mask];e=p-t
                rows.append({'origin':origin,'source':name,'group':group,'n':int(mask.sum()),'MAE':float(np.abs(e).mean()),
                    'RMSE':float(np.sqrt((e**2).mean())),'MAPE':float(100*np.mean(np.abs(e)/t)),
                    'signed_percentage_bias':float(100*np.mean(e/t)),
                    'overprediction_fraction':float(np.mean(e>0)),'mean_truth':float(t.mean()),'mean_prediction':float(p.mean())})
        delta=100*(np.abs(sources['v4'][origin]-truth)-np.abs(sources['v3'][origin]-truth))/truth
        for i in range(5):
            m=volume==i
            contributions.append({'origin':origin,'true_volume_bin':i,'n':int(m.sum()),'map_error_delta_points':float(delta[m].sum()/truth.size),
                'total_map_error_delta_points':float(delta.mean()),'share_of_signed_change':float(delta[m].sum()/delta.sum()) if abs(delta.sum())>1e-10 else None})
        assert abs(sum(r['map_error_delta_points'] for r in contributions if r['origin']==origin)-delta.mean())<1e-9
    for project in ['lstm_refinement','lstm_round4']:
        f=json.loads((ROOT.parent/project/'runs/main/frozen.json').read_text(encoding='utf-8'))
        for i,m in enumerate(f['members']):
            name=m['config']['name'];seed=m['config']['seed']
            for origin in [1439,1728]:
                p=ROOT.parent/project/'runs/main/final_models'/str(origin)/str(i)/'summary.json'
                r=json.loads(p.read_text()); updates=int(np.ceil(r['samples']/m['config']['batch_size']))*m['epochs']
                effort.append({'project':project,'config':name,'seed':seed,'origin':origin,'epochs':m['epochs'],'samples':r['samples'],'optimizer_updates':updates})
    pd.DataFrame(rows).to_csv(out/'slices.csv',index=False)
    pd.DataFrame(contributions).to_csv(out/'mape_contributions.csv',index=False)
    pd.DataFrame(effort).to_csv(out/'final_training_effort.csv',index=False)
    write_json(out/'provenance.json',{'inputs':inputs,'data':data.fingerprint,'code_sha256':sha(__file__),
        'scope':'Exposed history diagnostics only; no candidate selection from origin 1439.'})
    print(pd.DataFrame(rows).query("origin==1439 and group=='all'").to_string(index=False))
    print(pd.DataFrame(contributions).query('origin==1439').to_string(index=False))

if __name__=='__main__':main()
