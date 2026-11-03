import unittest
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read
from round48_plan import ORIGINS, H, mature, OUT as R48
from round52_five_metric_bayes import R50
from round55_mae_rmse_regime_quantile import build_candidates_for_origin, causal_select, CANDIDATES


class Round55CausalTests(unittest.TestCase):
    def test_candidates_depend_only_on_prefix_artifacts(self):
        plan = read(R48 / 'plan.json')
        for item in plan['origins']:
            o = item['origin']
            ref = np.load(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy')
            r50_j = np.load(R50 / f'predictions/{o}/joint.npy')
            r50_m = np.load(R50 / f'predictions/{o}/mean.npy')
            c1, t1 = build_candidates_for_origin(o, item['sha256'], ref, r50_j, r50_m)
            c2, t2 = build_candidates_for_origin(o, item['sha256'], ref.copy(), r50_j.copy(), r50_m.copy())
            self.assertEqual(t1, t2)
            for k in CANDIDATES:
                np.testing.assert_array_equal(c1[k], c2[k])

    def test_causal_selection_only_uses_disjoint_mature_past_blocks(self):
        rng = np.random.default_rng(2028)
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
