import unittest

import numpy as np

import pyBlindOpt.init as init
import pyBlindOpt.utils as utils
from pyBlindOpt.hc import HillClimbing
from pyBlindOpt.solutions import SolutionTracker

BOUNDS = np.array([[-5.0, 5.0]] * 3)


def sphere(x):
    return np.sum(np.atleast_2d(x) ** 2, axis=1)


class _Recorder:
    def __init__(self):
        self.x = []

    def __call__(self, x):
        self.x.append(np.array(x))
        return sphere(x)


class TestSolutionTracker(unittest.TestCase):
    def test_reads_back_the_points_of_a_transposing_sampler(self):
        for cls in (utils.HLCSampler, utils.CVTSampler):
            with self.subTest(sampler=cls.__name__):
                x = cls(np.random.default_rng(0)).sample(10, BOUNDS)
                tracker = SolutionTracker(BOUNDS)
                tracker.add(x, sphere(x))
                np.testing.assert_array_equal(tracker.positions, x)

    def test_empty(self):
        tracker = SolutionTracker(BOUNDS)
        tracker.add(np.empty((0, 3)), np.empty(0))
        self.assertEqual((len(tracker), tracker.n_evals), (0, 0))
        self.assertEqual(tracker.positions.shape, (0, 3))
        self.assertEqual(tracker.scores.shape, (0,))

    def test_drops_duplicates_and_keeps_evaluation_order(self):
        tracker = SolutionTracker(BOUNDS)
        first = np.array([3.0, 1.0])
        second = np.array([1.0, -0.0, 0.0, 2.0])
        zeros = np.zeros((4, 2))
        tracker.add(np.column_stack((first, zeros[:2])), np.array([9.0, 1.0]))
        tracker.add(np.column_stack((second, zeros)), np.array([7.0, 0.0, 5.0, 4.0]))
        np.testing.assert_array_equal(tracker.positions[:, 0], [3, 1, 0, 2])
        np.testing.assert_array_equal(tracker.scores, [9, 1, 0, 4])
        self.assertEqual(tracker.n_evals, 6)

    def test_input_is_copied_and_output_is_read_only(self):
        tracker = SolutionTracker(BOUNDS)
        x, f = np.ones((1, 3)), np.ones(1)
        tracker.add(x, f)
        x[:], f[:] = 7.0, 7.0
        np.testing.assert_array_equal(tracker.positions, np.ones((1, 3)))
        with self.assertRaises(ValueError):
            tracker.positions[0, 0] = 2.0
        with self.assertRaises(ValueError):
            tracker.scores[0] = 2.0

    def test_limit_keeps_the_best_and_a_share_of_the_rest(self):
        x = np.random.default_rng(0).uniform(-5, 5, (500, 3))
        f = sphere(x)
        f[3] = np.nan
        tracker = SolutionTracker(BOUNDS, max_size=40, elite_ratio=0.25, seed=1)
        tracker.add(x, f)
        self.assertEqual(len(tracker), 40)
        self.assertEqual(tracker.n_evals, 500)
        best = np.sort(f[np.isfinite(f)])[:10]
        self.assertTrue(np.all(np.isin(best, tracker.scores)))
        self.assertGreater(np.nanmax(tracker.scores), np.nanmedian(f))

    def test_memory_stays_bounded_without_reading(self):
        for ratio in (0.0, 1.0):
            tracker = SolutionTracker(BOUNDS, max_size=20, elite_ratio=ratio, seed=1)
            rng = np.random.default_rng(0)
            best = np.inf
            for _ in range(50):
                x = rng.uniform(-5, 5, (7, 3))
                tracker.add(x, sphere(x))
                best = min(best, sphere(x).min())
                self.assertLess(tracker._rows, 40)
            self.assertEqual(tracker.scores.min(), best)

    def test_rejects_bad_arguments(self):
        with self.assertRaises(ValueError):
            SolutionTracker(BOUNDS, max_size=1)
        for ratio in (1.1, -0.1):
            with self.assertRaises(ValueError):
                SolutionTracker(BOUNDS, elite_ratio=ratio)
        with self.assertRaises(ValueError):
            SolutionTracker(np.zeros(3))
        with self.assertRaises(ValueError):
            SolutionTracker(BOUNDS).add(np.zeros((2, 2)), np.zeros(2))


class TestSharing(unittest.TestCase):
    """Whatever the objective was asked is in the tracker, rejected points included."""

    def _assert_complete(self, tracker, objective):
        seen = np.vstack(objective.x)
        self.assertEqual(tracker.n_evals, len(seen))
        np.testing.assert_array_equal(np.unique(tracker.positions, axis=0), np.unique(seen, axis=0))
        np.testing.assert_array_equal(tracker.scores, sphere(tracker.positions))

    def test_optimizer(self):
        objective, tracker = _Recorder(), SolutionTracker(BOUNDS)
        HillClimbing(objective, BOUNDS, n_pop=6, n_iter=9, seed=1, solutions=tracker).optimize()
        self._assert_complete(tracker, objective)

    def test_optimizer_with_jobs(self):
        tracker = SolutionTracker(BOUNDS)
        HillClimbing(_scalar, BOUNDS, n_pop=4, n_iter=2, seed=1, n_jobs=2, solutions=tracker).optimize()
        self.assertEqual(tracker.n_evals, 12)

    def test_initializers(self):
        rng = np.random.default_rng(0)
        calls = {
            "obl": lambda f, t: init.opposition_based(f, BOUNDS, n_pop=6, solutions=t),
            "qobl": lambda f, t: init.quasi_opposition_based(f, BOUNDS, n_pop=6, n_rounds=2, solutions=t),
            "qrobl": lambda f, t: init.quasi_reflected_opposition_based(f, BOUNDS, n_pop=6, solutions=t),
            "gobl": lambda f, t: init.generalized_opposition_based(f, BOUNDS, n_pop=6, solutions=t),
            "cobl": lambda f, t: init.centroid_opposition_based(f, BOUNDS, n_pop=6, solutions=t),
            "round": lambda f, t: init.round_init(f, BOUNDS, utils.RandomSampler(rng), n_pop=6, solutions=t),
            "oblesa": lambda f, t: init.oblesa(f, BOUNDS, n_pop=6, seed=1, solutions=t),
        }
        for name, call in calls.items():
            with self.subTest(init=name):
                objective, tracker = _Recorder(), SolutionTracker(BOUNDS)
                call(objective, tracker)
                self.assertTrue(all(len(x) == 6 for x in objective.x))
                self._assert_complete(tracker, objective)


def _scalar(x):
    return float(np.sum(x**2))


if __name__ == "__main__":
    unittest.main()
