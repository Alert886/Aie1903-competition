"""Regression tests for the actual split/selection failure modes."""
import unittest
import numpy as np
from round33_protocol import *

class ValidationTests(unittest.TestCase):
    def test_overlapping_dev_check_is_rejected(self):
        with self.assertRaises(ValueError): assert_separate([720,864,1008],[576,1152,1439])
    def test_289th_label_must_be_visible(self):
        self.assertEqual(mature_origins(864),[])
        self.assertEqual(mature_origins(865),[576])
    def test_outer_windows_disjoint(self):
        self.assertEqual(disjoint(ORIGINS),list(OUTER))
        for i,o in enumerate(OUTER):assert_separate(OUTER[:i],[o])
    def test_no_current_or_future_scores_in_selection(self):
        y=np.ones((1728,30))*100
        ref={o:np.ones((H,30))*110 for o in ALL}
        better={o:np.ones((H,30))*105 for o in ALL}
        pool={'early_rebuilt':ref,'better':better}
        selected,record=select(1439,y,pool,ref)
        self.assertEqual(selected,'better');self.assertEqual(record['inner'],[576,1008])
        altered=y.copy();altered[1439:]=1e10
        self.assertEqual(select(1439,altered,pool,ref),(selected,record))
        # A spectacular result in a still-incomplete prior block cannot influence selection.
        other={o:v.copy() for o,v in better.items()};other[1152][:]=1e12
        self.assertEqual(select(1439,y,{'early_rebuilt':ref,'better':other},ref),(selected,record))
    def test_insufficient_evidence_returns_fixed_anchor(self):
        y=np.ones((1728,30));p={o:np.ones((H,30))*2 for o in ALL}
        self.assertEqual(select(1008,y,{'early_rebuilt':p},p)[0],'early_rebuilt')
    def test_pooled_rmse_is_not_mean_fold_rmse(self):
        y=np.ones((1728,30))*2e6;r={o:np.ones((H,30))*(2e6+1) for o in ALL};p={o:r[o].copy() for o in ALL}
        p[OUTER[-1]][:]=2e6+3
        result=evaluate(y,p,r)
        self.assertAlmostEqual(result['pooled_metrics']['RMSE'],np.sqrt(11/3))
        self.assertNotAlmostEqual(result['pooled_metrics']['RMSE'],np.mean([1,1,3]))
    def test_recipe_fit_future_mutation(self):
        from round33_reassess import experts,fit_predict,RECIPES
        y,_,_=data();b=anchor();ex=experts()
        for cfg in RECIPES:
            p,meta=fit_predict(y,1439,b,ex,cfg)
            altered=y.copy();altered[1439:]=1e12
            q,other=fit_predict(altered,1439,b,ex,cfg)
            np.testing.assert_array_equal(p,q);self.assertEqual(meta,other)

if __name__=='__main__': unittest.main()
