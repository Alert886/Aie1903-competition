import unittest
import numpy as np
from round33_protocol import read
from round48_plan import ORIGINS, H, mature, OUT as R48
from round64_toto2_t0beta_families import build_candidates_for_origin, causal_select, CANDIDATES, R56, R60, R61


class Round64CausalTests(unittest.TestCase):
    def test_toto2_candidates_verify_prefix_hashes(self):
        plan = read(R48 / 'plan.json')
        for item in plan['origins']:
            o = item['origin']
            ref = np.load(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy')
            p56 = np.load(R56 / f'predictions/{o}/fourier_r54_bridge.npy')
            p60 = np.load(R60 / f'predictions/{o}/gpu_gated_pareto.npy')
            p61 = np.load(R61 / f'predictions/{o}/cal_gpu_pareto_25.npy')
            c1 = build_candidates_for_origin(o, item['sha256'], ref, p56, p60, p61)
            c2 = build_candidates_for_origin(o, item['sha256'], ref.copy(), p56.copy(), p60.copy(), p61.copy())
            for k in CANDIDATES:
                np.testing.assert_array_equal(c1[k], c2[k])

    def test_causal_selection_only_uses_disjoint_mature_past_blocks(self):
        rng = np.random.default_rng(2036)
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
