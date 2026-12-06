import unittest
import numpy as np
import pandas as pd
from round33_protocol import ROOT
from round48_plan import ORIGINS, H, mature
from round56_fourier_regime_hybrid import causal_weekday_fourier, build_candidates_for_origin, causal_select, CANDIDATES, R54, R55


class Round56CausalTests(unittest.TestCase):
    def test_future_mutation_cannot_change_fourier_or_candidates(self):
        frame = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
        y = frame.iloc[:, 1:].to_numpy(float)
        for o in ORIGINS:
            r54 = np.load(R54 / f'predictions/{o}/ultra_high_35.npy')
            r55_ath = np.load(R55 / f'predictions/{o}/adaptive_tree_hybrid.npy')
            r55_st = np.load(R55 / f'predictions/{o}/adaptive_strong_tail.npy')
            mutated = y.copy()
            mutated[o:] = 1e12
            l1, a1, w1 = causal_weekday_fourier(y, o)
            l2, a2, w2 = causal_weekday_fourier(mutated, o)
            self.assertEqual(w1, w2)
            np.testing.assert_array_equal(l1, l2)
            np.testing.assert_array_equal(a1, a2)
            c1, _ = build_candidates_for_origin(y, o, r54, r55_ath, r55_st)
            c2, _ = build_candidates_for_origin(mutated, o, r54, r55_ath, r55_st)
            for k in CANDIDATES:
                np.testing.assert_array_equal(c1[k], c2[k])

    def test_causal_selection_only_uses_disjoint_mature_past_blocks(self):
        rng = np.random.default_rng(2029)
        y = rng.lognormal(12, 1, (1728, 30))
        base = {o: rng.lognormal(12, 1, (H, 30)) for o in ORIGINS}
        preds = {k: {o: base[o] * (0.97 + 0.01 * i) for o in ORIGINS} for i, k in enumerate(CANDIDATES)}
        for o in ORIGINS:
            mutated = y.copy()
            mutated[o:] = 1e12
            c1, info1 = causal_select(o, y[:o], preds, base)
            c2, info2 = causal_select(o, mutated[:o], preds, base)
            self.assertEqual(c1, c2)
            self.assertEqual(info1, info2)
            for s in info1['origins']:
                self.assertLessEqual(s + H, o)
                self.assertTrue(len(mature(s)) > 0)


if __name__ == '__main__':
    unittest.main()
