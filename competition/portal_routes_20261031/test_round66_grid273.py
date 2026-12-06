import unittest
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read
from round66_grid273_prepare import prepare_sunday_holdout, OUT
from round66_grid273_evaluate import causal_fourier


class Grid273SundayProtocolTests(unittest.TestCase):
    def test_sunday_mutation_cannot_change_weekday_train_or_inference_input(self):
        table = pd.read_csv(ROOT / 'data/grid273/grid_train.csv')
        w1, s1, i1 = prepare_sunday_holdout(table)
        mutated = table.copy()
        mask = pd.to_datetime(table.iloc[:, 0]).dt.dayofweek == 6
        mutated.loc[mask, table.columns[1:]] = 1e12
        w2, _, i2 = prepare_sunday_holdout(mutated)
        pd.testing.assert_frame_equal(w1, w2)
        pd.testing.assert_frame_equal(i1, i2)

    def test_forward_prefix_fourier_ignores_future_mutations(self):
        table = pd.read_csv(ROOT / 'data/grid273/grid_train.csv')
        y = table.iloc[:, 1:].to_numpy(float)
        for o in (336, 625, 861, 1150, 1439):
            mutated = y.copy()
            mutated[o:] = 1e12
            l1, a1 = causal_fourier(y[:o], o, 'fwd')
            l2, a2 = causal_fourier(mutated[:o], o, 'fwd')
            np.testing.assert_array_equal(l1, l2)
            np.testing.assert_array_equal(a1, a2)


if __name__ == '__main__':
    unittest.main()
