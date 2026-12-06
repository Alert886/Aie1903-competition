"""Targeted checks for objective correctness and label-leakage boundaries."""
from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from search_ensemble import freeze_bias
from distribution_action import bayes_action, objective_terms, quadrature_weights, matured_pairs, prediction


class Checks(unittest.TestCase):
    def test_bias_does_not_fit_its_selection_labels(self):
        p = np.full((24, 3), 2e6)
        enabled, bias, score = freeze_bias(p, p, p * 1.2, p)
        self.assertFalse(enabled)
        np.testing.assert_array_equal(bias, np.ones(3))
        self.assertAlmostEqual(score["MAE"], 4e5)

    def test_bias_refits_only_after_selection(self):
        p = np.full((24, 3), 2e6)
        enabled, bias, score = freeze_bias(p * 1.1, p, p * 1.3, p)
        self.assertTrue(enabled)
        np.testing.assert_allclose(bias, 1.2)
        self.assertAlmostEqual(score["MAE"], 4e5)

    def test_missing_fit_disables_bias(self):
        p = np.full((24, 3), 2e6)
        enabled, bias, _ = freeze_bias(p, None, p * 1.3, p)
        self.assertFalse(enabled)
        np.testing.assert_array_equal(bias, np.ones(3))

    def test_matured_boundary_and_overlap(self):
        class Cache:
            def raw_base(self, origin):
                return np.full((289, 2), origin)
        v = np.arange(1200 * 2).reshape(1200, 2)
        y, p, t = matured_pairs(Cache(), v, 864)
        self.assertEqual((t[0], t[-1], len(t)), (288, 863, 576))
        np.testing.assert_array_equal(y, v[288:864])
        np.testing.assert_array_equal(p[t == 576], [[576, 576]])
        poisoned = v.copy()
        poisoned[864:] = -999
        np.testing.assert_array_equal(matured_pairs(Cache(), poisoned, 864)[0], y)

    def test_quadrature_mass(self):
        w = quadrature_weights(np.arange(1, 10) / 10)
        np.testing.assert_allclose(w, [0.15] + [0.1] * 7 + [0.15])
        self.assertAlmostEqual(w.sum(), 1)

    def test_convex_action_against_exhaustive_grid(self):
        rng = np.random.default_rng(20260924)
        levels = np.arange(1, 10) / 10
        scales = {"mae": 3e5, "rmse": 9e5, "mape": .55, "m3": .4, "m6": .35,
                  "prevalence_m3": .6, "prevalence_m6": .25}
        q = np.sort(rng.lognormal(13, 1.5, (12, 9)), axis=-1)
        actions = bayes_action(q, levels, scales)
        for row, action in zip(q, actions):
            support, weights, coeff, _ = objective_terms(row, levels, scales)
            def objective(x):
                delta = np.asarray(x)[..., None] - support
                return (np.abs(delta) * coeff).sum(-1) + (delta ** 2 * weights).sum(-1) / (2 * scales["rmse"] ** 2)
            grid = np.r_[np.linspace(support.min(), support.max(), 10001), support]
            self.assertLessEqual(float(objective(action)), float(objective(grid).min()) + 1e-8)

    def test_degenerate_distribution(self):
        scales = {"mae": 3e5, "rmse": 9e5, "mape": .55, "m3": .4, "m6": .35,
                  "prevalence_m3": .6, "prevalence_m6": .25}
        levels = np.arange(1, 10) / 10
        q = np.full((3, 9), 1e6)
        np.testing.assert_allclose(bayes_action(q, levels, scales), 1e6)
        plan = {"bisection_steps": 40, "action_clip_relative_to_base": [.5, 1.5], "final_weight": .25}
        out, _ = prediction(q, levels, scales, np.full(3, 1e5), plan)
        np.testing.assert_allclose(out, 112500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
