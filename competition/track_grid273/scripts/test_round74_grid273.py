import unittest
import numpy as np
import pandas as pd
from round33_protocol import ROOT
from round74_grid273_relative_risk import make_grid_features, crossfit_tree_delta, OUT as R74


class Grid273Round74Tests(unittest.TestCase):
    def test_future_mutation_cannot_change_features_or_tree_delta(self):
        table = pd.read_csv(ROOT / 'data/grid273/grid_train.csv')
        y = table.iloc[:, 1:].to_numpy(float)
        p_dummy = np.ones((289, 273)) * 50000.0
        for o in (336, 625, 861):
            mutated = y.copy()
            mutated[o:] = 1e12
            f1, qc1, ps1, p4_1, p5_1 = make_grid_features('fwd', y[:o], o, p_dummy)
            f2, qc2, ps2, p4_2, p5_2 = make_grid_features('fwd', mutated[:o], o, p_dummy)
            np.testing.assert_array_equal(f1, f2)
            np.testing.assert_array_equal(qc1, qc2)
            np.testing.assert_array_equal(ps1, ps2)
            np.testing.assert_array_equal(p4_1, p4_2)
            np.testing.assert_array_equal(p5_1, p5_2)

    def test_exported_csvs_match_template_and_are_valid(self):
        template = pd.read_csv(ROOT / 'data/grid273/grid_test.csv')
        for fname in [
            'grid273_R74_RELATIVE_RISK_PARETO_BALANCED.csv',
            'grid273_R74_RELATIVE_RISK_STRONG_M1E5.csv',
            'grid273_R74_RELATIVE_RISK_STRONG_M1E4.csv',
        ]:
            df = pd.read_csv(R74 / 'submissions' / fname)
            self.assertEqual(df.shape, (289, 274))
            self.assertEqual(list(df.columns), list(template.columns))
            self.assertTrue(df.iloc[:, 0].equals(template.iloc[:, 0]))
            vals = df.iloc[:, 1:].to_numpy(float)
            self.assertTrue(np.isfinite(vals).all())
            self.assertTrue((vals >= 1.0).all())


if __name__ == '__main__':
    unittest.main()
