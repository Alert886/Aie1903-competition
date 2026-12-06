from pathlib import Path
import sys,json,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'lstm_hybrid'))
from blend import Data,arrays,metrics,decision,METRICS,sha,write_json

def transform(f,l,mode,weight):
    if mode=='arithmetic': return (1-weight)*f+weight*l
    d=np.log1p(l)-np.log1p(f)
    if mode=='level_log_ratio': d=np.broadcast_to(d.mean(0,keepdims=True),d.shape).copy()
    elif 'shape' in mode:
        d=d-d.mean(0,keepdims=True)
        if mode.startswith('smooth'):
            width=int(mode.split('_')[0][6:]); radius=width//2
            padded=np.pad(d,((radius,radius),(0,0)),mode='edge')
            sums=np.concatenate([np.zeros((1,d.shape[1])),padded.cumsum(0)])
            d=(sums[width:]-sums[:-width])/width
        d=d-d.mean(0,keepdims=True)
    d=np.clip(d,-np.log(1.5),np.log(1.5))
    return np.maximum(np.expm1(np.log1p(f)+weight*d),0.)

def evaluate(data,foundation,lstm,mode,weight,origins):
    folds=[]
    for o in origins:
        t=data.values[o:o+289]; ref=metrics(t,foundation[o])
        score=metrics(t,transform(foundation[o],lstm[o],mode,weight)); d=decision(score,ref)
        folds.append({'origin':o,'scores':score,'reference':ref,**d})
    return {'mode':mode,'weight':weight,'folds':folds,'strict_pass':all(f['passes'] for f in folds),
        'worst_origin_ratio':max(f['relative_mean'] for f in folds),'mean_ratio':float(np.mean([f['relative_mean'] for f in folds]))}

def main():
    out=ROOT/'runs/prediction_screen';out.mkdir(parents=True,exist_ok=True)
    if (out/'screening.json').exists():raise FileExistsError('Screen immutable')
    protocol=json.loads((ROOT/'protocol.json').read_text()); data=Data(); origins=protocol['selection_origins']
    refdir=ROOT.parent/'lstm_scratch/runs/main/reference';manifest=json.loads((refdir/'manifest.json').read_text())
    foundation={o:np.load(refdir/f'fusion_{o}.npy') for o in origins}
    for o in origins:assert sha(refdir/f'fusion_{o}.npy')==manifest['files'][f'fusion_{o}.npy']
    sources={};inputs={}
    for name,project in [('v3','lstm_refinement'),('v4','lstm_round4')]:
        _,all_predictions,provenance=arrays(ROOT.parent/project,data)
        sources[name]={o:all_predictions[o] for o in origins};inputs.update(provenance)
    write_json(out/'registered.json',{'protocol_sha256':sha(ROOT/'protocol.json'),'code_sha256':sha(__file__),
        'data':data.fingerprint,'inputs':inputs,'registered_at':time.time(),'ranking_uses_origins':origins})
    rows=[]
    for name,lstm in sources.items():
        for mode in protocol['prediction_transforms']:
            for weight in protocol['lstm_weights']:
                row=evaluate(data,foundation,lstm,mode,weight,origins);row['source']=name;rows.append(row)
    rows.sort(key=lambda r:(not r['strict_pass'],r['worst_origin_ratio'],r['mean_ratio'],r['weight']))
    write_json(out/'screening.json',rows)
    pd.DataFrame([{k:v for k,v in r.items() if k!='folds'} for r in rows]).to_csv(out/'screening.csv',index=False)
    passed=[r for r in rows if r['strict_pass']]
    write_json(out/'decision.json',{'strict_qualifiers':len(passed),'best':passed[0] if passed else None,
        'expanded_validation_pending':True,'history_not_used_to_rank':True})
    print(pd.DataFrame([{k:v for k,v in r.items() if k!='folds'} for r in rows[:12]]).to_string(index=False))
    print('STRICT_QUALIFIERS',len(passed))

if __name__=='__main__':main()
