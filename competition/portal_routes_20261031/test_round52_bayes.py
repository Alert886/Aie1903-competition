import unittest
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round52_five_metric_bayes import (
    prefix_scales,
    five_metric_bayes_decision,
    load_composite_deciles,
    causal_select,
)


class Round52CausalTests(unittest.TestCase):
    def test_future_mutation_cannot_change_prefix_scales_or_bayes_decision(self):
        frame = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
        y = frame.iloc[:, 1:].to_numpy(float)
        plan = read(R48 / 'plan.json')
        for item in plan['origins']:
            o = item['origin']
            mutated = y.copy()
            mutated[o:] = 1e12
            s1 = prefix_scales(y, o)
            s2 = prefix_scales(mutated, o)
            self.assertEqual(s1, s2)
            deciles = load_composite_deciles(o, item['sha256'])
            p1, idx1 = five_metric_bayes_decision(deciles, s1, 2.0)
            p2, idx2 = five_metric_bayes_decision(deciles, s2, 2.0)
            np.testing.assert_array_equal(p1, p2)
            np.testing.assert_array_equal(idx1, idx2)

    def test_causal_selection_only_uses_disjoint_mature_past_blocks(self):
        rng = np.random.default_rng(1903)
        y = rng.lognormal(12, 1, (1728, 30))
        base = {o: rng.lognormal(12, 1, (H, 30)) for o in ORIGINS}
        preds = {k: {o: base[o] * (0.98 + 0.01 * i) for o in ORIGINS} for i, k in enumerate(('hybrid_bayes_tree', 'pure_bayes', 'anchored_bayes'))}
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
