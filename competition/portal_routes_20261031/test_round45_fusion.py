import unittest
import numpy as np
import pandas as pd
from round45_fusion import fuse

class Consensus(unittest.TestCase):
    def inputs(self,level=1e5,sign=1):
        dates=pd.date_range('2024-12-06 23:50',periods=289,freq='5min')
        b=np.full((289,30),level);a=b+sign*250
        d=np.full((5,289,30),sign*1000.);ex=np.repeat(b[...,None],12,axis=-1)
        return b,a,d,ex,dates

    def test_four_votes_required_and_friday_unchanged(self):
        b,a,d,e,ts=self.inputs();d[-2:]*=-1
        p,_=fuse(b,a,d,e,ts);np.testing.assert_array_equal(p,a)
        d[-2]*=-1;p,_=fuse(b,a,d,e,ts)
        np.testing.assert_array_equal(p[:2],a[:2]);np.testing.assert_allclose(p[2:]-a[2:],50)

    def test_high_negative_increment_suppressed(self):
        b,a,d,e,ts=self.inputs(2e6,-1)
        p,_=fuse(b,a,d,e,ts);np.testing.assert_array_equal(p,a)
        raw,_=fuse(b,a,d,e,ts,protect=False);self.assertTrue((raw[2:]<a[2:]).all())

    def test_uncertain_high_positive_increment_suppressed(self):
        b,a,d,e,ts=self.inputs(9e5,1);e[...,:6]=4e5;e[...,6:]=2e6
        p,_=fuse(b,a,d,e,ts);np.testing.assert_array_equal(p,a)

    def test_bound_and_direction_disagreement(self):
        b,a,d,e,ts=self.inputs();d*=1e6
        p,_=fuse(b,a,d,e,ts);self.assertLessEqual(float(abs(p-a).max()),.02*float(b.max())+1e-8)
        d*=-1;p,_=fuse(b,a,d,e,ts);np.testing.assert_array_equal(p,a)

if __name__=='__main__':unittest.main()
