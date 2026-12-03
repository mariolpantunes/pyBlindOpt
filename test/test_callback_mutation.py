"""Tests for the Callback API (`CallbackResult`, triggers) and `EmptySpaceMutation`."""

import unittest
from typing import Any

import numpy as np

from pyBlindOpt import de
from pyBlindOpt.callback import (
    CallbackResult,
    EmptySpaceMutation,
    PeriodicTrigger,
    ProbabilisticTrigger,
    StagnationTrigger,
)


def _sphere(x):
    return np.sum((np.atleast_2d(x) - 0.3) ** 2, axis=1)


def _edited(out: CallbackResult | np.ndarray | None) -> np.ndarray:
    """Extracts the edited population from a CallbackResult or ndarray."""
    assert out is not None
    if isinstance(out, CallbackResult):
        assert out.population is not None
        return out.population
    return out


class TestTriggersAndResult(unittest.TestCase):
    def setUp(self):
        self.pop = np.zeros((6, 2))
        self.scores = np.arange(6.0)

    def test_callback_result_validation(self):
        res = CallbackResult(population=self.pop, accept="better", full_batch=True)
        self.assertEqual(res.accept, "better")
        self.assertTrue(res.full_batch)
        with self.assertRaises(ValueError):
            CallbackResult(accept="invalid")  # type: ignore[reportArgumentType]

    def test_periodic_trigger(self):
        trig = PeriodicTrigger(interval=3, warmup=2)
        fired = [e for e in range(10) if trig(e, self.scores, self.pop)]
        self.assertEqual(fired, [2, 5, 8])
        with self.assertRaises(ValueError):
            PeriodicTrigger(interval=0)
        with self.assertRaises(ValueError):
            PeriodicTrigger(warmup=-1)

    def test_probabilistic_trigger(self):
        trig = ProbabilisticTrigger(probability=1.0, warmup=2, cooldown=3, seed=0)
        fired = [e for e in range(9) if trig(e, self.scores, self.pop)]
        self.assertEqual(fired, [2, 5, 8])
        for kw in ({"probability": 0.0}, {"warmup": -1}, {"cooldown": -1}):
            with self.assertRaises(ValueError):
                ProbabilisticTrigger(**kw)  # type: ignore[reportArgumentType]

    def test_stagnation_trigger(self):
        trig = StagnationTrigger(patience=3, warmup=0, cooldown=4)
        for epoch in range(5):
            self.assertFalse(trig(epoch, self.scores - epoch * 0.5, self.pop))
        flat = self.scores - 2.0
        self.assertFalse(trig(5, flat, self.pop))
        self.assertFalse(trig(6, flat, self.pop))
        self.assertTrue(trig(7, flat, self.pop))
        for epoch in range(8, 11):
            self.assertFalse(trig(epoch, flat, self.pop))
        for kw in ({"patience": 0}, {"min_delta": -1.0}, {"warmup": -1}, {"cooldown": -1}):
            with self.assertRaises(ValueError):
                StagnationTrigger(**kw)  # type: ignore[reportArgumentType]


class TestEmptySpaceMutation(unittest.TestCase):
    def setUp(self):
        self.bounds = np.array([[0.0, 1.0]] * 3)
        rng = np.random.default_rng(1)
        self.pop = rng.uniform(0, 1, (12, 3))
        self.scores = _sphere(self.pop)

    def _cb(self, bounds=None, **kw):
        kw.setdefault(
            "trigger", ProbabilisticTrigger(probability=1.0, warmup=0, cooldown=0, seed=0)
        )
        kw.setdefault("scope", "global")
        kw.setdefault("seed", 0)
        return EmptySpaceMutation(self.bounds if bounds is None else bounds, **kw)

    def test_archives_every_epoch_once_per_row(self):
        cb = self._cb(trigger=PeriodicTrigger(interval=100, warmup=100))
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
        out = _edited(self._cb(fraction=0.25, scope="global")(0, np.zeros(12), pop))
        moved = np.any(out != pop, axis=1)
        self.assertGreater(np.abs(out[moved] - 0.5).max(), 0.1)

    def test_envelope_scope_stays_near_population(self):
        pop = 0.5 + 0.02 * np.random.default_rng(2).standard_normal((12, 3))
        cb = self._cb(fraction=0.25, scope="envelope", envelope_pad=0.5)
        out = _edited(cb(0, _sphere(pop), pop))
        moved = np.any(out != pop, axis=1)
        # All replaced rows stay well inside the local envelope around 0.5.
        self.assertLess(np.abs(out[moved] - 0.5).max(), 0.25)

    def test_fitness_terrain_pulls_toward_good_points(self):
        rng = np.random.default_rng(3)
        good = 0.2 + 0.05 * rng.standard_normal((20, 2))
        bad = 0.8 + 0.05 * rng.standard_normal((20, 2))
        pop = np.clip(np.vstack([good, bad]), 0, 1)
        scores = np.r_[np.zeros(20), np.ones(20)]
        bounds = np.array([[0.0, 1.0]] * 2)
        dist = {}
        for w in (0.0, 1.0):
            cb = self._cb(
                bounds, fraction=0.25, fitness_weight=w, adaptive_weight=False, seed=4
            )
            out = _edited(cb(0, scores, pop))
            moved = np.any(out != pop, axis=1)
            dist[w] = np.linalg.norm(out[moved] - 0.2, axis=1).mean()
        self.assertLess(dist[1.0], dist[0.0])

    def test_fixed_dimension_stays_fixed(self):
        bounds = self.bounds.copy()
        bounds[1] = [0.3, 0.3]
        pop = self.pop.copy()
        pop[:, 1] = 0.3
        out = _edited(self._cb(bounds, fraction=0.5)(0, _sphere(pop), pop))
        self.assertTrue(np.all(out[:, 1] == 0.3))

    def test_log_dims_stay_in_bounds(self):
        bounds = np.array([[1e-9, 1e-2], [0.0, 1.0]])
        pop = np.column_stack(
            (np.full(10, 1e-3) * (1 + 1e-3 * np.arange(10)), np.linspace(0, 1, 10))
        )
        out = _edited(
            self._cb(bounds, fraction=0.4, log_dims=np.array([True, False]))(
                0, np.arange(10.0), pop
            )
        )
        self.assertTrue(np.all((out[:, 0] >= 1e-9) & (out[:, 0] <= 1e-2)))
        self.assertLess(out[:, 0].min(), 1e-4)

    def test_failed_member_is_replaced_first(self):
        scores = self.scores.copy()
        scores[0] = np.nan
        out = _edited(self._cb(fraction=0.1)(0, scores, self.pop))
        self.assertTrue(np.any(out[0] != self.pop[0]))

    def test_hybrid_anchors_keep_elite_and_coverage(self):
        rng = np.random.default_rng(6)
        elite = 0.2 + 0.02 * rng.standard_normal((40, 4))
        mid = rng.uniform(0, 1, (200, 4))
        pop = np.clip(np.vstack([elite, mid]), 0.0, 1.0)
        scores = np.r_[np.linspace(0.0, 0.1, 40), np.linspace(1.0, 5.0, 200)]
        cb = self._cb(
            bounds=np.array([[0.0, 1.0]] * 4),
            trigger=PeriodicTrigger(interval=100, warmup=100),
            anchors=20,
            elite_ratio=0.3,
        )
        cb(0, scores, pop)
        idx = cb._sample_anchors(cb.archive_f)
        self.assertEqual(idx.size, 20)
        self.assertEqual(len(set(idx.tolist())), 20)
        self.assertEqual(idx[0], 0)
        self.assertGreaterEqual(int(np.sum(idx < 40)), 6)
        self.assertGreaterEqual(int(np.sum(idx >= 40)), 10)

    def test_anchors_use_the_toroidal_distance(self):
        bounds = np.array([[0.0, 1.0]])
        pop = np.array([[0.02], [0.98], [0.5]])
        cb = EmptySpaceMutation(
            bounds,
            trigger=PeriodicTrigger(interval=100, warmup=100),
            anchors=2,
            elite_ratio=0.0,
            p=0.5,
            seed=0,
        )
        cb(0, np.array([0.0, 1.0, 1.0]), pop)
        self.assertEqual(cb._sample_anchors(cb.archive_f).tolist(), [0, 2])

    def test_same_seed_same_result(self):
        a = _edited(self._cb(seed=5)(0, self.scores, self.pop))
        b = _edited(self._cb(seed=5)(0, self.scores, self.pop))
        np.testing.assert_array_equal(a, b)

    def test_rejects_bad_arguments(self):
        bad: list[dict[str, Any]] = [
            {"fraction": 1.0},
            {"scope": "invalid"},
            {"envelope_pad": -0.1},
            {"accept": "invalid"},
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

    def test_full_batch_preserves_n_pop_contract(self):
        batches: list[int] = []

        def objective(x):
            arr = np.atleast_2d(x)
            batches.append(arr.shape[0])
            return _sphere(arr)

        cb = EmptySpaceMutation(
            self.bounds,
            trigger=PeriodicTrigger(interval=5, warmup=1),
            full_batch=True,
            accept="better",
            seed=0,
        )
        _, score = de.differential_evolution(
            objective, self.bounds, n_iter=20, n_pop=16, callback=[cb], seed=0
        )
        self.assertTrue(np.isfinite(score))
        self.assertGreater(cb.events, 0)
        self.assertEqual(set(batches), {16})

    def test_optimizer_evaluates_the_replaced_members(self):
        calls = []

        def objective(x):
            calls.append(np.atleast_2d(x).shape[0])
            return _sphere(x)

        cb = EmptySpaceMutation(
            self.bounds,
            trigger=ProbabilisticTrigger(probability=0.5, warmup=1, cooldown=0, seed=0),
            seed=0,
        )
        best, score = de.differential_evolution(
            objective, self.bounds, n_iter=40, n_pop=16, callback=[cb], seed=0
        )
        self.assertLess(score, 1e-3)
        self.assertEqual(len(best), 3)
        self.assertGreater(cb.events, 0)
        self.assertEqual(sum(calls), 16 + 40 * 16 + cb.replaced)

    def test_works_with_any_optimizer(self):
        from pyBlindOpt import ga, gwo, hho, pso

        runs = {
            "pso": pso.particle_swarm_optimization,
            "gwo": gwo.grey_wolf_optimization,
            "ga": ga.genetic_algorithm,
            "hho": hho.harris_hawks_optimization,
        }
        for name, run in runs.items():
            with self.subTest(optimizer=name):
                cb = EmptySpaceMutation(
                    self.bounds,
                    trigger=ProbabilisticTrigger(probability=0.5, warmup=1, seed=0),
                    seed=0,
                )
                _, score = run(_sphere, self.bounds, n_iter=30, n_pop=16, callback=[cb], seed=0)
                self.assertTrue(np.isfinite(score))
                self.assertGreater(cb.events, 0)
                self.assertGreater(len(cb.archive_f), 16)


if __name__ == "__main__":
    unittest.main()
