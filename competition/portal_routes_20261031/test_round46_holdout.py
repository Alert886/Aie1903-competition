import unittest
import numpy as np
import pandas as pd
from round46_holdout import FOLDS, prepare, TRAIN_END, INFER, H
from round46_evaluate import candidates


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(TRAIN_END * 30, dtype=float).reshape(TRAIN_END, 30) + 1
        self.dates = pd.date_range('2024-11-30 23:50', periods=INFER + H, freq='5min')

    def test_all_folds_exclude_labels_and_overlapping_input_windows(self):
        for fold, (lo, hi) in enumerate(FOLDS):
            a = prepare(self.x, self.dates, fold)
            t, slot = np.where(a['leads'] >= 0); start = t - a['leads'][t, slot]
            self.assertFalse(((t >= lo) & (t < hi)).any())
            self.assertFalse(((start > lo) & (start - 48 < hi)).any())
            self.assertLess(t.max(), TRAIN_END)
            self.assertTrue(np.isfinite(a['prefix'][-48:]).all())

    def test_mutation_cannot_change_any_training_or_inference_input(self):
        for fold, (lo, hi) in enumerate(FOLDS):
            x = self.x.copy(); x[lo:hi] = 1e12
            a = prepare(self.x, self.dates, fold); b = prepare(x, self.dates, fold)
            for name in a: np.testing.assert_equal(a[name], b[name])

    def test_boundary_windows_are_not_mistakenly_purged(self):
        lo, hi = FOLDS[1]; a = prepare(self.x, self.dates, 1)
        starts = np.unique(np.where(a['leads'] >= 0)[0] - a['leads'][a['leads'] >= 0])
        self.assertIn(lo, starts)  # input ends before the first heldout point
        self.assertIn(hi + 48, starts)  # input begins after the last heldout point
        self.assertNotIn(lo + 1, starts)
        self.assertNotIn(hi + 47, starts)

    def test_consensus_retraction_is_bounded_and_weekdays_unchanged(self):
        rng = np.random.default_rng(42); b = rng.uniform(1, 2e6, (289, 30))
        eq = np.broadcast_to(b, (5, 289, 30)).copy()
        we = eq * rng.uniform(.3, 1.7, eq.shape)
        experts = np.repeat(b[..., None], 12, -1)
        dates = pd.date_range('2024-12-06 23:50', periods=289, freq='5min')
        pool = candidates(b, eq, we, experts, dates)
        for p in pool.values():
            self.assertTrue(np.isfinite(p).all() and (p >= 0).all())
            np.testing.assert_array_equal(p[:2], b[:2])
        self.assertLessEqual(np.max(abs(pool['R46_consensus_retraction'] - b) / b), .05000001)


if __name__ == '__main__': unittest.main()
