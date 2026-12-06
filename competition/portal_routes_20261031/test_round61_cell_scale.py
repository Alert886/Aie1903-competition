import unittest
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read
from round48_plan import ORIGINS, H, mature, OUT as R48
from round61_cell_scale_calibrated_gpu_pareto import cell_weekday_anchor, build_candidates_for_origin, causal_select, CANDIDATES, R56, R59, R60


class Round61CausalTests(unittest.TestCase):
    def test_future_mutation_cannot_change_cell_anchor_or_candidates(self):
        frame = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
        y = frame.iloc[:, 1:].to_numpy(float)
        for o in ORIGINS:
            ref = np.load(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy')
            p56 = np.load(R56 / f'predictions/{o}/fourier_r54_bridge.npy')
            p59 = np.load(R59 / f'predictions/{o}/pareto_bridge_50_50.npy')
            p60 = np.load(R60 / f'predictions/{o}/gpu_gated_pareto.npy')
            mutated = y.copy()
            mutated[o:] = 1e12
            a1, w1 = cell_weekday_anchor(y, o)
            a2, w2 = cell_weekday_anchor(mutated, o)
            self.assertEqual(w1, w2)
            np.testing.assert_array_equal(a1, a2)
            c1, _, m1 = build_candidates_for_origin(y, o, ref, p56, p59, p60)
            c2, _, m2 = build_candidates_for_origin(mutated, o, ref, p56, p59, p60)
            np.testing.assert_array_equal(m1, m2)
            for k in CANDIDATES:
                np.testing.assert_array_equal(c1[k], c2[k])

    def test_causal_selection_only_uses_disjoint_mature_past_blocks(self):
        rng = np.random.default_rng(2034)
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
