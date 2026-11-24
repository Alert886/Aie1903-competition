"""Checks that affect acceptance of this continuation, not legacy lineage certification."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from solve_native import build,score
from train_joint import feature

P=Path(__file__).resolve().parent

def main():
    df=pd.read_csv(P/'inputs/weekday_train.csv');y=df.iloc[:,1:].to_numpy(float)
    ts=pd.to_datetime(df.iloc[:,0]);assert len(y)==1438 and len(df.columns)==274
    assert (ts.diff().dropna()==pd.Timedelta(minutes=5)).all()
    assert ts.iloc[0]==pd.Timestamp('2024-12-02 00:00:00')
    ta=np.load(P/'inputs/teammate_aligned.npz');q=np.load(P/'native_mixture.npz');ex=np.load(P/'inputs/r66_extra_preds.npz')
    g1=np.load(P/'g1_g2_trained.npz');g4=np.load(P/'g4_heavy_itrans.npz')
    w=np.array(json.loads((P/'native_frozen.json').read_text())['weights'])
    pred=np.load(P/'native_predictions.npz');results=json.loads((P/'native_result.json').read_text())
    for o in [861,1150,1439,1728]:
        b,d=build(o,ta,q,g1,g4);p=np.maximum(b+d@w,0)
        np.testing.assert_allclose(p,pred[f'p_{o}'],rtol=1e-12,atol=1e-7)
        if o<1728:
            np.testing.assert_allclose(score(y[o-290:o-290+289],p),results['windows'][str(o)]['metrics'],rtol=1e-12)
            mutation=y.copy();mutation[o-290:]=np.random.default_rng(o).uniform(1e8,1e9,mutation[o-290:].shape)
            old=feature(o,y,ta,q,ex);new=feature(o,mutation,ta,q,ex)
            for a,b in zip(old,new):np.testing.assert_array_equal(a,b)
    for name in ['native_predictions.npz','joint_predictions.npz','capped_predictions.npz']:
        a=np.load(P/name)
        for k in a.files:
            p=a[k];assert p.shape==(289,273) and np.isfinite(p).all() and p.min()>=0,(name,k)
    actual=json.loads((P/'joint_result.json').read_text())['provenance']
    for o,r in actual.items():assert r['max_target']<int(o) and r['min_target']>=290
    result={'native_reconstructed_all_origins':True,'native_report_metrics_recomputed':True,
            'joint_feature_future_mutation_invariance':True,'array_shape_and_nonnegative_finite':True,
            'new_joint_training_max_targets_before_origins':True,
            'scope':'new continuation calculations only; does not certify old cache selection or provide a blind holdout'}
    (P/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
