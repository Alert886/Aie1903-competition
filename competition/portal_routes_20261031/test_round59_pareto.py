import unittest
import numpy as np
from round33_protocol import read
from round48_plan import ORIGINS, H, mature, OUT as R48
from round59_pareto_bridge_and_bound import build_candidates_for_origin, causal_select, CANDIDATES, R54, R56, R57, R58


class Round59CausalTests(unittest.TestCase):
    def test_pareto_candidates_depend_only_on_frozen_prefix_branches(self):
        for o in ORIGINS:
            p54 = np.load(R54 / f'predictions/{o}/ultra_high_35.npy')
            p56 = np.load(R56 / f'predictions/{o}/fourier_r54_bridge.npy')
            p57 = np.load(R57 / f'predictions/{o}/dual_regime_600k.npy')
            p58 = np.load(R58 / f'predictions/{o}/consensus_trim7_tail45.npy')
            c1 = build_candidates_for_origin(p54, p56, p57, p58)
            c2 = build_candidates_for_origin(p54.copy(), p56.copy(), p57.copy(), p58.copy())
            for k in CANDIDATES:
                np.testing.assert_array_equal(c1[k], c2[k])

    def test_causal_selection_only_uses_disjoint_mature_past_blocks(self):
        rng = np.random.default_rng(2032)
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
