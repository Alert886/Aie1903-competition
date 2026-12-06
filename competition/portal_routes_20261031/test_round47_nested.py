import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from round46_holdout import prepare as single, FOLDS, INFER, H
from round47_protocol import prepare, PAIRS
from round47_calibrate import features, objective, predict, choose_and_fit


class NestedTests(unittest.TestCase):
    def test_single_fold_matches_existing_r46(self):
        x = np.arange(1728*30, dtype=float).reshape(1728, 30)+1
        dates = pd.date_range('2024-11-30 23:50', periods=INFER+H, freq='5min')
        for f in range(4):
            a, b = prepare(x, dates, (f,)), single(x, dates, f)
            for k in a: np.testing.assert_equal(a[k], b[k])

    def test_both_blocks_excluded_and_mutation_invariant(self):
        x = np.arange(1728*30, dtype=float).reshape(1728, 30)+1
        dates = pd.date_range('2024-11-30 23:50', periods=INFER+H, freq='5min')
        for pair in PAIRS:
            a = prepare(x, dates, pair); changed = x.copy()
            for f in pair:
                lo, hi = FOLDS[f]; changed[lo:hi] = 1e12
            b = prepare(changed, dates, pair)
            for k in a: np.testing.assert_equal(a[k], b[k])
            t, k = np.where(a['leads'] >= 0); starts = t-a['leads'][t, k]
            for f in pair:
                lo, hi = FOLDS[f]
                self.assertFalse(((t >= lo)&(t < hi)).any())
                self.assertFalse(((starts > lo)&(starts-48 < hi)).any())

    def test_objective_gradient_and_prediction_bounds(self):
        rng = np.random.default_rng(42); b = rng.uniform(1e4, 3e6, (24, 30))
        y = b*rng.uniform(.7, 1.3, b.shape)
        experts = {'timestral_raw_median':b*1.1, 'lstm_simple':b*.9}
        x = features(b, experts, 'flow_experts'); theta = rng.uniform(-.03, .03, x.shape[-1])
        loss, grad = objective(theta, y, b, x); numerical = []
        for i in range(len(theta)):
            d = np.zeros_like(theta); d[i] = 1e-6
            numerical.append((objective(theta+d, y, b, x)[0]-objective(theta-d, y, b, x)[0])/2e-6)
        np.testing.assert_allclose(grad, numerical, atol=1e-5, rtol=1e-4)
        p = predict(b, x, theta*100)
        self.assertTrue((p >= 0).all())
        self.assertLessEqual(abs(p/b-1).max(), .150000001)

    def test_outer_truth_cannot_change_selection_weights_or_prediction(self):
        b = np.tile(np.linspace(1e5, 3e6, 30), (288, 1)); y = b*1.05
        experts = {'timestral_raw_median':b*1.1, 'lstm_simple':b*.9}
        inner = {i:b.copy() for i in (1, 2, 3)}
        p, a = choose_and_fit(y, 0, inner, b, experts)
        changed = y.copy(); changed[:72] = 1e12
        q, c = choose_and_fit(changed, 0, inner, b, experts)
        np.testing.assert_array_equal(p, q)
        self.assertEqual(a, c)
        self.assertNotEqual(a['selection'], 'identity')

    def test_rejected_inner_candidates_preserve_reference_exactly(self):
        b = np.tile(np.linspace(1e5, 3e6, 30), (288, 1)); y = b*1.05
        experts = {'timestral_raw_median':b*1.1, 'lstm_simple':b*.9}
        def zero_fit(y, base, x):
            return np.zeros(x.shape[-1]), dict(iterations=0, loss=1., success=True)
        with patch('round47_calibrate.fit', side_effect=zero_fit):
            p, selection = choose_and_fit(y, 0, {i:b.copy() for i in (1, 2, 3)}, b, experts)
        self.assertEqual(selection['selection'], 'identity')
        np.testing.assert_array_equal(p, b)


if __name__ == '__main__': unittest.main()
