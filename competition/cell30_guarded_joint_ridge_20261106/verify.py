"""Check archive integrity, parameter replay, pooled metrics and CSV contract."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from fusion import PRIMARY,ORIGINS,H,METRICS,read,predict,metrics,ridge_from_parameters,verify_manifest

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',type=Path,required=True);parser.add_argument('--record',type=Path)
    args=parser.parse_args();bundle=args.bundle
    count=verify_manifest(bundle)
    y=pd.read_csv(bundle/'data/train.csv').iloc[:,1:].to_numpy(float)
    predictions={};ridge_differences={};differences={}
    for o in ORIGINS:
        folder=bundle/f'origins/{o}'
        p=predict(bundle,o);predictions[o]=p
        expected=np.load(folder/'expected_prediction.npy')
        differences[str(o)]=float(np.max(abs(p-expected)))
        np.testing.assert_allclose(p,expected,rtol=1e-12,atol=1e-7)
        rp=ridge_from_parameters(y[:o],read(folder/'ridge_parameters.json'))
        re=np.load(folder/'ridge_prediction.npy')
        ridge_differences[str(o)]=float(np.max(abs(rp-re)))
        np.testing.assert_allclose(rp,re,rtol=1e-11,atol=1e-6)
    yy=np.concatenate([y[o:o+H] for o in PRIMARY]);pp=np.concatenate([predictions[o] for o in PRIMARY])
    score=metrics(yy,pp)
    recorded=read(bundle/'metadata.json')['model']['vs_lora']['metrics']
    reference=np.array([recorded[m] for m in METRICS])
    np.testing.assert_allclose(score,reference,rtol=1e-12,atol=1e-7)
    comparisons={}
    for control in ['anchor','r83']:
        b=np.concatenate([np.load(bundle/f'origins/{o}/{control}.npy') for o in PRIMARY])
        gains=100*(1-score/metrics(yy,b))
        assert (gains>0).all()
        windows=[metrics(y[o:o+H],predictions[o])[:2]<metrics(y[o:o+H],np.load(bundle/f'origins/{o}/{control}.npy'))[:2] for o in PRIMARY]
        wins=sum(bool(w.all()) for w in windows);assert wins>=2
        comparisons[control]=dict(gains_pct=dict(zip(METRICS,gains.tolist())),dual_absolute_winning_windows=wins)
    csv=pd.read_csv(bundle/'CELL30_GUARDED_JOINT_RIDGE_RESEARCH.csv');template=pd.read_csv(bundle/'data/test_template.csv')
    assert csv.shape==template.shape==(289,31) and list(csv)==list(template) and csv.iloc[:,0].equals(template.iloc[:,0])
    np.testing.assert_allclose(csv.iloc[:,1:].to_numpy(float),predictions[1728],rtol=1e-12,atol=1e-7)
    assert np.isfinite(csv.iloc[:,1:]).all().all() and (csv.iloc[:,1:]>=1).all().all()
    out=dict(status='passed',manifest_files_verified=count,fusion_replay_max_absolute_difference=differences,
       ridge_parameter_replay_max_absolute_difference=ridge_differences,
       pooled_metrics=dict(zip(METRICS,score.tolist())),comparisons=comparisons,csv_contract_valid=True,
       post_selection_development=True,independent_hidden_test=False,official_score_available=False,official_submission=False)
    if args.record:args.record.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(out,ensure_ascii=False))

if __name__=='__main__':main()
