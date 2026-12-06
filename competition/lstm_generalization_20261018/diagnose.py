"""Read-only DEV diagnosis of the frozen pure LSTM run; never reads CONF arrays."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'lstm_refine_20261018'
sys.path.insert(0,str(PREVIOUS))
import reconstruction as r
from cache_complement import vec,describe,BASE,arr
DEV=[720,864,1008]
NAMES=['point_supervised','point_pretrain600','normal_supervised','normal_pretrain600']
STEPS=[100,300,600]

def main():
    r.runtime();data=r.Data();rows=[];drifts=[];representation=[];hashes={};coverage=[]
    for origin in DEV:
        origins=np.arange(288,origin,6);mask=origins[:,None]+np.arange(289)<origin
        coverage.append({'origin':origin,'windows':len(origins),'complete_windows':int(mask.all(1).sum()),
            'partial_windows':int((~mask.all(1)).sum()),'unique_target_timestamps':origin-288,
            'consecutive_input_overlap_fraction':282/288,'horizon_0_labels':int(mask[:,0].sum()),
            'horizon_288_labels':int(mask[:,-1].sum()),'mean_labels_per_window':float(mask.sum(1).mean())})
    for name in NAMES:
        for origin in DEV:
            folder=PREVIOUS/f'runs/ssl_models/{name}/42/{origin}'
            meta=r.read_json(folder/'complete.json');y=data.values[origin:origin+289]
            pred0=np.load(folder/'prediction0100.npy');score0=vec(y,pred0)
            for step in STEPS:
                path=folder/f'prediction{step:04}.npy';p=np.load(path);hashes[str(path.relative_to(ROOT.parent))]=r.sha(path)
                m=vec(y,p);h=next(q for q in meta['history'] if q['stage']=='forecast' and q['steps']==step)
                bands={}
                for band,mask in [('low',y<3e5),('mid',(y>=3e5)&(y<1e6)),('high',y>=1e6)]:
                    err=p[mask]-y[mask];prior=pred0[mask]-y[mask]
                    bands[band]={'n':int(mask.sum()),'MAPE':float(np.mean(abs(err)/y[mask])*100),
                      'MAPE_change_from100_percent':float((np.mean(abs(err)/y[mask])/np.mean(abs(prior)/y[mask])-1)*100),
                      'signed_percentage_error':float(np.mean(err/y[mask])*100),
                      'raw_mean_bias':float(np.mean(err))}
                horizons={}
                for label,ix in [('early',slice(0,96)),('middle',slice(96,192)),('late',slice(192,289))]:
                    a=vec(y[ix],p[ix]);b=vec(y[ix],pred0[ix])
                    horizons[label]={'mean_error_change_from100_percent':float((a/b).mean()-1)*100}
                rows.append({'name':name,'origin':origin,'step':step,'train_objective':h['loss'],
                    'metrics':dict(zip(['MAE','RMSE','MAPE','M3','M6'],m.tolist())),
                    'error_change_from100_percent':float((m/score0).mean()-1)*100,
                    'error_gap_vs_pure9_percent':float((m/vec(y,arr(BASE,origin))).mean()-1)*100,
                    'bands':bands,'horizons':horizons})
            for step in [100,600]:
                p=folder/f'step{step:04}.pt';hashes[str(p.relative_to(ROOT.parent))]=r.sha(p)
            model0,bank=r.load(folder/'step0100.pt',origin,'cpu');model1,_=r.load(folder/'step0600.pt',origin,'cpu')
            state0=model0.state_dict();state1=model1.state_dict()
            for group in sorted({k.split('.')[0] for k in state0}):
                a=torch.cat([v.flatten() for k,v in state0.items() if k.split('.')[0]==group]);b=torch.cat([v.flatten() for k,v in state1.items() if k.split('.')[0]==group])
                drifts.append({'name':name,'origin':origin,'group':group,'parameters':a.numel(),
                    'relative_l2_drift_percent':float((b-a).norm()/a.norm().clamp_min(1e-12)*100)})
            model0.eval();model1.eval()
            with torch.inference_mode():
                a=model0.encode(bank.batch(predict=True))[0].flatten(1);b=model1.encode(bank.batch(predict=True))[0].flatten(1)
            representation.append({'name':name,'origin':origin,
                'encoder_relative_change_percent':float((b-a).norm()/a.norm()*100),
                'mean_cell_cosine_similarity':float(torch.nn.functional.cosine_similarity(a,b,dim=1).mean())})
    result={'development_only':True,'no_confirmation_values_read':True,'data':data.fingerprint,
        'input_hashes':hashes,'coverage':coverage,'checkpoints':rows,'parameter_drift':drifts,'representation_drift':representation}
    r.write_json(ROOT/'runs/diagnosis.json',result)
    summary=[]
    for name in NAMES:
        initial=[x for x in rows if x['name']==name and x['step']==100]
        last=[x for x in rows if x['name']==name and x['step']==600]
        summary.append({'name':name,'train_loss_change_percent':float((np.mean([x['train_objective'] for x in last])/np.mean([x['train_objective'] for x in initial])-1)*100),
            'dev_error_change_percent':float(np.mean([x['error_change_from100_percent'] for x in last])),
            'band_MAPE_change_percent':{band:float(np.mean([x['bands'][band]['MAPE_change_from100_percent'] for x in last])) for band in ['low','mid','high']},
            'signed_percentage_bias_100_to600':{band:[float(np.mean([x['bands'][band]['signed_percentage_error'] for x in part])) for part in [initial,last]] for band in ['low','mid','high']},
            'encoder_change_percent':float(np.mean([x['encoder_relative_change_percent'] for x in representation if x['name']==name]))})
    r.write_json(ROOT/'runs/diagnosis_summary.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
