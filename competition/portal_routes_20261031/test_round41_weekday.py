"""Boundary tests for weekday-only retrospective Sunday transfer."""
import unittest
import numpy as np
import pandas as pd
from round41_prepare import prepare
from round41_fit import OUT,ORIGINS,INNER,mature,simple_controls,at_quantile,integral
from round33_protocol import ROOT,read,metrics,sha
from common import metrics as archived_metrics


class TestWeekdayHoldout(unittest.TestCase):
    def test_sunday_and_weekday_inputs_are_disjoint(self):
        table=pd.read_csv(ROOT/'data/cell30/cell_30_train.csv')
        train,holdout,inputs=prepare(table)
        changed=table.copy();m=pd.to_datetime(changed.iloc[:,0]).dt.dayofweek==6
        changed.loc[m,changed.columns[1:]]=1e12
        t2,_,i2=prepare(changed)
        pd.testing.assert_frame_equal(train,t2);pd.testing.assert_frame_equal(inputs,i2)
        self.assertEqual((len(train),len(holdout),len(inputs)),(1438,288,1440))
        self.assertFalse(set(train.iloc[:,0])&set(holdout.iloc[:,0]))

    def test_mature_labels_and_neural_training(self):
        self.assertEqual(mature(576),[]);self.assertEqual(mature(865),[576]);self.assertEqual(mature(1440),[576,865])
        self.assertGreaterEqual(INNER[1],INNER[0]+289)
        for path in (OUT/'neural').glob('*/*/*/complete.json'):
            m=read(path);self.assertLess(m['last_training_label'],m['train_cutoff'])
            self.assertLessEqual(m['train_cutoff'],1438);self.assertTrue(m['reload_equal'])
        self.assertEqual(len(list((OUT/'neural').glob('*/*/*/complete.json'))),12)

    def test_controls_do_not_read_future_and_289th_lag_is_observed(self):
        y=np.arange(1438*30,dtype=float).reshape(1438,30)+1
        inputs=np.concatenate([y,y[-2:]])
        a=simple_controls(y,inputs,576)
        y2=y.copy();y2[576:]=1e12;v2=inputs.copy();v2[576:]=2e12
        b=simple_controls(y2,v2,576)
        for name in a:np.testing.assert_array_equal(a[name],b[name])
        p=simple_controls(y,inputs,1440)['weekday_last_day']
        np.testing.assert_array_equal(p[0],inputs[1152]);np.testing.assert_array_equal(p[288],inputs[1152])

    def test_quantile_interpolation_and_scoring(self):
        levels=np.arange(1,10)/10;q=np.broadcast_to(levels[:,None,None],(9,289,30))
        np.testing.assert_allclose(at_quantile(q,levels,.45),.45)
        np.testing.assert_allclose(integral(q,levels),.5)
        y=np.array([[0.,1.,3e5,1e6,2e6]]);p=np.array([[10.,2.,2e5,9e5,2.3e6]])
        old=archived_metrics(y,p)
        np.testing.assert_allclose(metrics(y,p),[old[k] for k in ('MAE','RMSE','MAPE','MAPE_ge_300000','MAPE_ge_1000000')])

    def test_frozen_predictions_and_diagnostic_exports(self):
        manifest=read(OUT/'frozen/manifest.json')
        for name,digest in manifest['prediction_hashes'].items():self.assertEqual(sha(OUT/name),digest)
        files=list((OUT/'evaluation').glob('SUNDAY_DIAGNOSTIC_ONLY_*.csv'))
        self.assertEqual(len(files),len(manifest['models']))
        for path in files:
            name=path.stem.removeprefix('SUNDAY_DIAGNOSTIC_ONLY_');frame=pd.read_csv(path)
            self.assertEqual(frame.shape,(288,31))
            p=frame.iloc[:,1:].to_numpy(float);self.assertTrue(np.isfinite(p).all() and (p>=0).all())
            np.testing.assert_allclose(p,np.load(OUT/'frozen'/name/'prediction_1440.npy')[:288],rtol=1e-12,atol=1e-8)


if __name__=='__main__':unittest.main()
