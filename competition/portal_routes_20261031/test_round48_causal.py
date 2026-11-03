import unittest
import numpy as np
from round48_plan import ORIGINS, OUTER, H, mature
from round48_fit import design, history_features


class CausalTests(unittest.TestCase):
    def test_only_complete_disjoint_past_blocks_are_eligible(self):
        for o in ORIGINS:
            prior=mature(o)
            self.assertTrue(all(s+H<=o for s in prior))
            self.assertTrue(all(b>=a+H for a,b in zip(prior,prior[1:])))
        self.assertTrue(all(b>=a+H for a,b in zip(OUTER,OUTER[1:])))
        self.assertNotIn(625,mature(861))

    def test_future_mutation_cannot_change_any_state_feature(self):
        rng=np.random.default_rng(42);y=rng.lognormal(12,1,(1728,30));b=rng.lognormal(12,1,(H,30))
        pool={'timestral_raw_median':b*1.1,'lstm_simple':b*.9}
        for o in ORIGINS:
            mutated=y.copy();mutated[o:]=1e12
            for method in ('state_experts','experts_only','state_only'):
                np.testing.assert_array_equal(design(y,o,b,pool,method),design(mutated,o,b,pool,method))

    def test_last_forecast_step_uses_observed_same_clock_only(self):
        y=np.ones((1728,30))*100;b=np.ones((H,30))*100
        for o in (336,861,1439):
            y[o:]=1e12
            a=history_features(y,o,b)
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a[0,:,:3],a[288,:,:3])
            y[:]=100


if __name__=='__main__':unittest.main()
