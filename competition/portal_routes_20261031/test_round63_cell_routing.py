import unittest
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read
from round48_plan import ORIGINS, H, mature, OUT as R48
from round63_per_cell_shrinkage_routing import build_expert_pool, fit_cell_weights, causal_select, CANDIDATES


class Round63CausalTests(unittest.TestCase):
    def test_future_mutation_cannot_change_pool_or_cell_weights(self):
        frame = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
        y = frame.iloc[:, 1:].to_numpy(float)
        plan = read(R48 / 'plan.json')
        pools1, pools2 = {}, {}
        for item in plan['origins']:
            o = item['origin']
            ref = np.load(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy')
            mutated = y.copy()
            mutated[o:] = 1e12
            pools1[o] = build_expert_pool(y, o, item['sha256'], ref)
            pools2[o] = build_expert_pool(mutated, o, item['sha256'], ref)
            np.testing.assert_array_equal(pools1[o], pools2[o])
            w1 = fit_cell_weights(o, y[:o], pools1)
            w2 = fit_cell_weights(o, mutated[:o], pools2)
            np.testing.assert_array_equal(w1, w2)

    def test_causal_selection_only_uses_disjoint_mature_past_blocks(self):
        rng = np.random.default_rng(2035)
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
