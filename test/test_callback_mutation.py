"""Tests for the `EmptySpaceMutation` callback."""

import unittest
from typing import Any

import numpy as np

from pyBlindOpt import de
from pyBlindOpt.callback import EmptySpaceMutation


def _sphere(x):
    return np.sum((np.atleast_2d(x) - 0.3) ** 2, axis=1)


def _edited(out: np.ndarray | None) -> np.ndarray:
    """The population an event returned (the callback returns None when nothing happens)."""
    assert out is not None
    return out


class TestEmptySpaceMutation(unittest.TestCase):
    def setUp(self):
        self.bounds = np.array([[0.0, 1.0]] * 3)
        rng = np.random.default_rng(1)
        self.pop = rng.uniform(0, 1, (12, 3))
        self.scores = _sphere(self.pop)

    def _cb(self, bounds=None, **kw):
        kw.setdefault("trigger", "probabilistic")
        kw.setdefault("probability", 1.0)
        kw.setdefault("warmup", 0)
        kw.setdefault("cooldown", 0)
        kw.setdefault("seed", 0)
        return EmptySpaceMutation(self.bounds if bounds is None else bounds, **kw)

    def test_archives_every_epoch_once_per_row(self):
        cb = self._cb(probability=1e-9)
        for epoch in range(3):
            self.assertIsNone(cb(epoch, self.scores, self.pop))
        self.assertEqual(cb.archive_f.size, 12)
        cb(3, self.scores[:4], self.pop[:4] + 0.01)
        self.assertEqual(cb.archive_f.size, 16)

    def test_replaces_only_the_worst(self):
        out = _edited(self._cb(fraction=0.25)(0, self.scores, self.pop))
        moved = np.any(out != self.pop, axis=1)
        self.assertEqual(set(np.flatnonzero(moved)), set(np.argsort(self.scores)[-3:]))
        self.assertTrue(np.all((out >= 0) & (out <= 1)))

    def test_candidates_go_to_empty_space(self):
        pop = 0.5 + 0.01 * np.random.default_rng(2).standard_normal((12, 3))
        out = _edited(self._cb(fraction=0.25)(0, np.zeros(12), pop))
        moved = np.any(out != pop, axis=1)
        self.assertGreater(np.abs(out[moved] - 0.5).max(), 0.1)

    def test_fitness_terrain_pulls_toward_good_points(self):
        # Archive: good points near 0.2, bad near 0.8; guided terrain lands nearer the good ones.
        rng = np.random.default_rng(3)
        good = 0.2 + 0.05 * rng.standard_normal((20, 2))
        bad = 0.8 + 0.05 * rng.standard_normal((20, 2))
        pop = np.clip(np.vstack([good, bad]), 0, 1)
        scores = np.r_[np.zeros(20), np.ones(20)]
        bounds = np.array([[0.0, 1.0]] * 2)
        dist = {}
        for w in (0.0, 1.0):
            cb = self._cb(bounds, fraction=0.25, fitness_weight=w, adaptive_weight=False, seed=4)
            out = _edited(cb(0, scores, pop))
            moved = np.any(out != pop, axis=1)
            dist[w] = np.linalg.norm(out[moved] - 0.2, axis=1).mean()
        self.assertLess(dist[1.0], dist[0.0])

    def test_warmup_and_probability(self):
        cb = self._cb(warmup=3)
        for epoch in range(3):
            self.assertIsNone(cb(epoch, self.scores, self.pop))
        self.assertEqual(cb.events, 0)

    def test_fixed_dimension_stays_fixed(self):
        bounds = self.bounds.copy()
        bounds[1] = [0.3, 0.3]
        pop = self.pop.copy()
        pop[:, 1] = 0.3
        out = _edited(self._cb(bounds, fraction=0.5)(0, _sphere(pop), pop))
        self.assertTrue(np.all(out[:, 1] == 0.3))

    def test_log_dims_stay_in_bounds(self):
        bounds = np.array([[1e-9, 1e-2], [0.0, 1.0]])
        pop = np.column_stack((np.full(10, 1e-3) * (1 + 1e-3 * np.arange(10)), np.linspace(0, 1, 10)))
        out = _edited(self._cb(bounds, fraction=0.4, log_dims=np.array([True, False]))(0, np.arange(10.0), pop))
        self.assertTrue(np.all((out[:, 0] >= 1e-9) & (out[:, 0] <= 1e-2)))
        self.assertLess(out[:, 0].min(), 1e-4)

    def test_failed_member_is_replaced_first(self):
        scores = self.scores.copy()
        scores[0] = np.nan
        out = _edited(self._cb(fraction=0.1)(0, scores, self.pop))
        self.assertTrue(np.any(out[0] != self.pop[0]))

    def test_archive_keeps_every_point(self):
        cb = self._cb(probability=1e-9, anchors=4)
        cb(0, self.scores, self.pop)
        self.assertEqual(cb.archive_f.size, 12)

    def test_anchors_spread_and_start_at_the_best(self):
        rng = np.random.default_rng(5)
        cluster = 0.3 + 1e-3 * rng.standard_normal((200, 3))
        spread = rng.uniform(0, 1, (10, 3))
        cb = self._cb(probability=1e-9, anchors=8, elite_ratio=0.0)
        cb(0, np.r_[np.zeros(1), np.ones(209)], np.vstack([cluster, spread]))
        idx = cb._sample_anchors(cb.archive_f)
        self.assertEqual(idx[0], 0)
        self.assertGreaterEqual(int(np.sum(idx >= 200)), 6)

    def test_hybrid_anchors_keep_elite_and_coverage(self):
        rng = np.random.default_rng(6)
        elite = 0.2 + 0.02 * rng.standard_normal((40, 4))
        mid = rng.uniform(0, 1, (200, 4))
        pop = np.clip(np.vstack([elite, mid]), 0.0, 1.0)
        scores = np.r_[np.linspace(0.0, 0.1, 40), np.linspace(1.0, 5.0, 200)]
        cb = self._cb(
            bounds=np.array([[0.0, 1.0]] * 4),
            probability=1e-9,
            anchors=20,
            elite_ratio=0.3,
        )
        cb(0, scores, pop)
        idx = cb._sample_anchors(cb.archive_f)
        self.assertEqual(idx.size, 20)
        self.assertEqual(len(set(idx.tolist())), 20)
        self.assertEqual(idx[0], 0)
        # At least the elite slice comes from the elite pool, and coverage comes from outside it.
        self.assertGreaterEqual(int(np.sum(idx < 40)), 6)
        self.assertGreaterEqual(int(np.sum(idx >= 40)), 10)

    def test_anchors_use_the_toroidal_distance(self):
        # On the torus 0.02 and 0.98 are neighbours: the second anchor is the point at 0.5.
        bounds = np.array([[0.0, 1.0]])
        pop = np.array([[0.02], [0.98], [0.5]])
        cb = EmptySpaceMutation(
            bounds, trigger="probabilistic", probability=1e-9, anchors=2, elite_ratio=0.0, p=0.5, seed=0
        )
        cb(0, np.array([0.0, 1.0, 1.0]), pop)
        self.assertEqual(cb._sample_anchors(cb.archive_f).tolist(), [0, 2])

    def test_stagnation_trigger_and_cooldown(self):
        cb = EmptySpaceMutation(
            self.bounds, trigger="stagnation", patience=3, cooldown=4, warmup=0, seed=0
        )
        # Improving every epoch: never fires.
        for epoch in range(5):
            self.assertIsNone(cb(epoch, self.scores - epoch * 0.5, self.pop))
        self.assertEqual(cb.events, 0)
        # Stagnate for 3 epochs: fires on the 3rd stagnant epoch.
        flat = self.scores - 2.0
        self.assertIsNone(cb(5, flat, self.pop))
        self.assertIsNone(cb(6, flat, self.pop))
        self.assertIsNotNone(cb(7, flat, self.pop))
        self.assertEqual(cb.events, 1)
        # Cooldown prevents immediate re-firing even if stagnant.
        for epoch in range(8, 11):
            self.assertIsNone(cb(epoch, flat, self.pop))
        self.assertEqual(cb.events, 1)

    def test_same_seed_same_result(self):
        a = _edited(self._cb(seed=5)(0, self.scores, self.pop))
        b = _edited(self._cb(seed=5)(0, self.scores, self.pop))
        np.testing.assert_array_equal(a, b)

    def test_rejects_bad_arguments(self):
        bad: list[dict[str, Any]] = [
            {"trigger": "invalid"},
            {"fraction": 1.0},
            {"probability": 0.0},
            {"patience": 0},
            {"min_delta": -1.0},
            {"cooldown": -1},
            {"warmup": -1},
            {"fitness_weight": -0.1},
            {"anchors": 1},
            {"elite_ratio": 1.0},
            {"p": 0.0},
            {"p": 1.5},
            {"k_cand": 0},
            {"log_dims": np.array([True, False, False])},
        ]
        for kw in bad:
            with self.assertRaises(ValueError):
                EmptySpaceMutation(np.array([[-1.0, 1.0]] * 3), **kw)

    def test_optimizer_evaluates_the_replaced_members(self):
        calls = []

        def objective(x):
            calls.append(np.atleast_2d(x).shape[0])
            return _sphere(x)

        cb = EmptySpaceMutation(
            self.bounds, trigger="probabilistic", probability=0.5, cooldown=0, seed=0
        )
        best, score = de.differential_evolution(objective, self.bounds, n_iter=40, n_pop=16,
                                                callback=[cb], seed=0)
        self.assertLess(score, 1e-3)
        self.assertEqual(len(best), 3)
        self.assertGreater(cb.events, 0)
        self.assertEqual(sum(calls), 16 + 40 * 16 + cb.replaced)

    def test_works_with_any_optimizer(self):
        from pyBlindOpt import ga, gwo, hho, pso
        runs = {"pso": pso.particle_swarm_optimization, "gwo": gwo.grey_wolf_optimization,
                "ga": ga.genetic_algorithm, "hho": hho.harris_hawks_optimization}
        for name, run in runs.items():
            with self.subTest(optimizer=name):
                cb = EmptySpaceMutation(
                    self.bounds, trigger="probabilistic", probability=0.5, cooldown=0, seed=0
                )
                _, score = run(_sphere, self.bounds, n_iter=30, n_pop=16, callback=[cb], seed=0)
                self.assertTrue(np.isfinite(score))
                self.assertGreater(cb.events, 0)
                self.assertGreater(len(cb.archive_f), 16)


if __name__ == "__main__":
    unittest.main()
