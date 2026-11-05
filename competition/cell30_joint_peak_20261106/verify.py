import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from model import read,verify_bundles,predict,baseline,PRIMARY,ORIGINS,H,METRICS

def main():
    p=argparse.ArgumentParser();p.add_argument('--upgrade',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--record',type=Path)
    args=p.parse_args();counts=verify_bundles(args.upgrade,args.previous)
    values=pd.read_csv(args.previous/'data/train.csv').iloc[:,1:].to_numpy(float);predictions={};differences={}
    for origin in ORIGINS:
        pred=predict(args.upgrade,args.previous,origin,values);expected=np.load(args.upgrade/f'origins/{origin}/expected_prediction.npy')
        np.testing.assert_allclose(pred,expected,rtol=1e-12,atol=1e-7)
        predictions[origin]=pred;differences[str(origin)]=float(np.max(abs(pred-expected)))
    yy=np.concatenate([values[o:o+H] for o in PRIMARY]);pp=np.concatenate([predictions[o] for o in PRIMARY])
    score=baseline.metrics(yy,pp)
    verified=read(args.upgrade/'experiments/joint_training/upgrade_verification.json')
    np.testing.assert_allclose(score,[verified['vs_published']['metrics'][m] for m in METRICS],rtol=1e-12,atol=1e-7)
    ref={o:baseline.predict(args.previous,o) for o in PRIMARY};bs=baseline.metrics(yy,np.concatenate([ref[o] for o in PRIMARY]))
    gains=100*(1-score/bs);assert (gains>0).all()
    wins=sum(bool((baseline.metrics(values[o:o+H],predictions[o])[:2]<baseline.metrics(values[o:o+H],ref[o])[:2]).all()) for o in PRIMARY);assert wins>=2
    table=pd.read_csv(args.upgrade/'CELL30_JOINT_UPGRADE_RESEARCH.csv');template=pd.read_csv(args.previous/'data/test_template.csv')
    assert table.shape==(289,31) and list(table)==list(template) and table.iloc[:,0].equals(template.iloc[:,0])
    np.testing.assert_allclose(table.iloc[:,1:].to_numpy(float),predictions[1728],rtol=1e-12,atol=1e-7)
    result=dict(status='passed',**counts,replay_max_absolute_difference=differences,pooled_metrics=dict(zip(METRICS,score.tolist())),
        gains_pct_vs_published=dict(zip(METRICS,gains.tolist())),dual_absolute_winning_windows=wins,
        csv_contract_valid=True,post_selection_development=True,independent_hidden_test=False,official_submission=False)
    if args.record:args.record.write_bytes((json.dumps(result,indent=2)+'\n').encode())
    print(json.dumps(result))
if __name__=='__main__':main()
