"""Verify archived forecasts, causal parameter boundaries and pooled metrics."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import substantial_model as m

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',required=True);parser.add_argument('--output');args=parser.parse_args()
    root=Path(args.bundle);files=m.verify_manifest(root);y=pd.read_csv(root/'cell_30_train.csv').iloc[:,1:].to_numpy(float)
    preds={};references={};errors={}
    for o in m.ORIGINS:
        preds[o]=m.predict(root,o);references[o]=np.load(root/f'origins/{o}/reference.npy')
        expected=np.load(root/f'origins/{o}/expected_prediction.npy')
        error=float(np.max(abs(expected-preds[o])));assert np.allclose(expected,preds[o],rtol=1e-12,atol=1e-7),(o,error)
        errors[o]=error
    yy=np.concatenate([y[o:o+m.H] for o in m.PRIMARY]);pp=np.concatenate([preds[o] for o in m.PRIMARY]);rr=np.concatenate([references[o] for o in m.PRIMARY])
    actual=m.metrics(yy,pp);reference=m.metrics(yy,rr);gain=(1-actual/reference)*100
    selected=m.read(root/'selection.json')['selected'];recorded=np.array([selected['metrics'][k] for k in m.METRICS])
    assert np.allclose(recorded,actual,rtol=1e-12,atol=1e-7)
    wins=[]
    for o in m.PRIMARY:
        a=m.metrics(y[o:o+m.H],preds[o]);b=m.metrics(y[o:o+m.H],references[o]);wins.append(bool(np.all(a[:2]<b[:2])))
    assert (gain>0).all() and sum(wins)>=2
    template=pd.read_csv(root/'cell_30_test.csv');csv=pd.read_csv(root/'CELL30_SUBSTANTIAL_RESEARCH.csv')
    assert csv.shape==(289,31) and csv.columns.equals(template.columns) and csv.iloc[:,0].equals(template.iloc[:,0])
    assert np.allclose(csv.iloc[:,1:].to_numpy(float),preds[1728],rtol=1e-12,atol=1e-7)
    result=dict(status='passed',manifest_files=files,replay_max_abs_errors=errors,metrics=dict(zip(m.METRICS,actual)),reference_metrics=dict(zip(m.METRICS,reference)),gains_pct=dict(zip(m.METRICS,gain)),dual_absolute_winning_windows=sum(wins),practical_target_passed=bool(np.min(gain)>=.1),post_selection_development=True,independent_hidden_test=False,automatic_submission=False)
    if args.output:Path(args.output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
