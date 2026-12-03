"""Unit tests for the Andean Condor Algorithm (`pyBlindOpt.aca`)."""

import typing
import unittest

import numpy as np

import pyBlindOpt.aca as aca
import pyBlindOpt.functions as functions


class TestAndeanCondorAlgorithm(unittest.TestCase):
    def setUp(self):
        self.bounds = np.array([[-5.0, 5.0]] * 4)

    def test_converges_on_sphere(self):
        best_pos, best_score = aca.andean_condor_algorithm(
            functions.sphere,
            self.bounds,
            n_pop=10,
            n_iter=200,
            seed=42,
        )
        self.assertEqual(best_pos.shape, (4,))
        self.assertTrue(np.all((best_pos >= -5.0) & (best_pos <= 5.0)))
        self.assertLess(best_score, 1e-2)

    def test_small_population_n_pop_two(self):
        # MQL5 benchmark showed n_pop=2 is a key operating regime for ACA.
        best_pos, best_score = aca.andean_condor_algorithm(
            functions.sphere,
            self.bounds,
            n_pop=2,
            n_iter=300,
            seed=7,
        )
        self.assertEqual(best_pos.shape, (4,))
        self.assertLess(best_score, 1e-2)

    def test_one_dimensional_problem(self):
        bounds_1d = np.array([[-10.0, 10.0]])
        best_pos, best_score = aca.andean_condor_algorithm(
            functions.sphere,
            bounds_1d,
            n_pop=6,
            n_iter=80,
            seed=1,
        )
        self.assertEqual(best_pos.shape, (1,))
        self.assertLess(best_score, 1e-2)

    def test_deterministic_with_same_seed(self):
        p1, s1 = aca.andean_condor_algorithm(
            functions.rastrigin, self.bounds, n_pop=10, n_iter=40, seed=123
        )
        p2, s2 = aca.andean_condor_algorithm(
            functions.rastrigin, self.bounds, n_pop=10, n_iter=40, seed=123
        )
        np.testing.assert_array_equal(p1, p2)
        self.assertEqual(s1, s2)

    def test_debug_returns_history(self):
        best_pos, best_score, hist = aca.andean_condor_algorithm(
            functions.sphere, self.bounds, n_pop=8, n_iter=15, debug=True, seed=0
        )
        self.assertEqual(best_pos.shape, (4,))
        self.assertTrue(np.isfinite(best_score))
        self.assertEqual(len(hist), 3)
        self.assertEqual(len(hist[0]), 15)

    def test_pure_intensification_and_pure_exploration(self):
        # dp=1, pc=0 -> all intensification; dp=0, pc=0 -> all exploration.
        for dp in (0.0, 1.0):
            with self.subTest(dp=dp):
                _, score = aca.andean_condor_algorithm(
                    functions.sphere,
                    self.bounds,
                    dp=dp,
                    pc=0.0,
                    n_pop=8,
                    n_iter=20,
                    seed=0,
                )
                self.assertTrue(np.isfinite(score))

    def test_custom_scales(self):
        _, score = aca.andean_condor_algorithm(
            functions.sphere,
            self.bounds,
            scales=(0.2, 0.02),
            n_pop=8,
            n_iter=50,
            seed=0,
        )
        self.assertLess(score, 1.0)

    def test_rejects_invalid_parameters(self):
        bad: list[dict[str, typing.Any]] = [
            {"dp": -0.1},
            {"dp": 1.1},
            {"pc": -0.1},
            {"pc": 1.1},
            {"scales": ()},
            {"scales": (0.1, 0.0)},
            {"scales": (-0.1,)},
        ]
        for kw in bad:
            with self.subTest(**kw), self.assertRaises(ValueError):
                aca.AndeanCondorAlgorithm(functions.sphere, self.bounds, **kw)


if __name__ == "__main__":
    unittest.main()
