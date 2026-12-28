"""Tests for the Callback API (`CallbackResult`, triggers) and `EmptySpaceMutation`."""

import dataclasses
import unittest
import unittest.mock as mock
from typing import Any

import numpy as np

from pyBlindOpt import de, init, utils
from pyBlindOpt.callback import (
    CallbackResult,
    ClampBounds,
    CountEpochs,
    EarlyStopping,
    EmptySpaceMutation,
    PatienceStopping,
    PeriodicTrigger,
    ProbabilisticTrigger,
    StagnationTrigger,
)
from pyBlindOpt.optimizer import Optimizer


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
        default = CallbackResult()
        self.assertFalse(default.stop)
        self.assertIsNone(default.population)
        self.assertEqual(default.accept, "always")
        self.assertFalse(default.full_batch)

        res = CallbackResult(population=self.pop, accept="better", full_batch=True)
        self.assertEqual(res.accept, "better")
        self.assertTrue(res.full_batch)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            res.stop = True  # type: ignore[misc]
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

    def test_stagnation_trigger_all_nonfinite(self):
        trig = StagnationTrigger(patience=2, warmup=0, cooldown=1)
        nan_scores = np.full(6, np.nan)
        self.assertFalse(trig(0, nan_scores, self.pop))
        self.assertTrue(trig(1, nan_scores, self.pop))


class TestBuiltinCallbacks(unittest.TestCase):
    def setUp(self):
        self.bounds = np.array([[-1.0, 1.0], [0.0, 2.0]])
        self.pop = np.array([[0.0, 1.0], [0.5, 0.5], [-0.5, 1.5]])

    def test_early_stopping_edge_cases(self):
        cb = EarlyStopping(threshold=0.5)
        self.assertFalse(cb(0, np.array([0.5, 1.0, np.nan]), self.pop))
        self.assertEqual(cb.epoch, 0)
        self.assertTrue(cb(1, np.array([0.49, np.nan, 2.0]), self.pop))
        self.assertEqual(cb.epoch, 1)
        # All NaN stops immediately without emitting RuntimeWarning.
        self.assertTrue(cb(2, np.full(3, np.nan), self.pop))
        self.assertTrue(EarlyStopping(threshold=-1.0)(3, np.array([-np.inf, 0.0]), self.pop))

    def test_patience_stopping_edge_cases(self):
        cb = PatienceStopping(patience=2, min_delta=0.1, percentage=True)
        self.assertFalse(cb(0, np.array([10.0, 20.0]), self.pop))
        # 5% improvement is below 10% threshold -> wait=1
        self.assertFalse(cb(1, np.array([9.5, 20.0]), self.pop))
        # 20% improvement resets wait=0
        self.assertFalse(cb(2, np.array([8.0, 20.0]), self.pop))
        self.assertEqual(cb.wait, 0)
        # All-NaN epochs count as stagnation until patience is exhausted.
        self.assertFalse(cb(3, np.full(2, np.nan), self.pop))
        self.assertTrue(cb(4, np.full(2, np.nan), self.pop))

        # Negative best_score with percentage=True and -inf guard.
        neg = PatienceStopping(patience=2, min_delta=0.1, percentage=True)
        self.assertFalse(neg(0, np.array([-10.0]), self.pop))
        self.assertFalse(neg(1, np.array([-10.5]), self.pop))  # needs < -11.0
        self.assertFalse(neg(2, np.array([-11.5]), self.pop))  # resets wait
        self.assertEqual(neg.wait, 0)
        inf_cb = PatienceStopping(patience=1, min_delta=0.0, percentage=True)
        self.assertFalse(inf_cb(0, np.array([-np.inf]), self.pop))
        self.assertTrue(inf_cb(1, np.array([-np.inf]), self.pop))

        for kw in ({"patience": 0}, {"min_delta": -0.1}):
            with self.assertRaises(ValueError):
                PatienceStopping(**kw)  # type: ignore[reportArgumentType]

    def test_count_epochs(self):
        counter = CountEpochs()
        self.assertEqual(counter.epoch, 0)
        self.assertIsNone(counter(0, np.zeros(3), self.pop))
        self.assertEqual(counter.epoch, 1)
        self.assertIsNone(counter(4, np.zeros(3), self.pop))
        self.assertEqual(counter.epoch, 5)

    def test_clamp_bounds_fast_path_trigger_and_result(self):
        cb = ClampBounds(self.bounds, full_batch=True)
        # Already feasible -> returns None (no allocation).
        self.assertIsNone(cb(0, np.zeros(3), self.pop))

        oob = self.pop.copy()
        oob[0, 0] = -5.0
        oob[2, 1] = 9.0
        res = cb(1, np.zeros(3), oob)
        self.assertIsInstance(res, CallbackResult)
        assert res is not None and res.population is not None
        self.assertEqual(res.accept, "always")
        self.assertTrue(res.full_batch)
        self.assertEqual(res.population[0, 0], -1.0)
        self.assertEqual(res.population[2, 1], 2.0)

        # Trigger-gated ClampBounds skips when trigger is False.
        gated = ClampBounds(self.bounds, trigger=PeriodicTrigger(interval=2, warmup=1))
        self.assertIsNone(gated(0, np.zeros(3), oob))
        self.assertIsNotNone(gated(1, np.zeros(3), oob))

        for bad in (np.array([0.0, 1.0]), np.array([[0.0, 1.0, 2.0]]), np.array([[2.0, 1.0]])):
            with self.assertRaises(ValueError):
                ClampBounds(bad)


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
            {"search_mode": "invalid"},
            {"radius": 0.0},
            {"radius": 1.5},
            {"radius_target": 0},
            {"k_cand": 0},
            {"log_dims": np.array([True, False, False])},
            {"log_dims": np.array([True, False])},
        ]
        for kw in bad:
            with self.assertRaises(ValueError):
                EmptySpaceMutation(np.array([[-1.0, 1.0]] * 3), **kw)
        for bad_bounds in (np.array([0.0, 1.0]), np.array([[2.0, 1.0]])):
            with self.assertRaises(ValueError):
                EmptySpaceMutation(bad_bounds)

    def test_edge_cases_fixed_tiny_nonfinite_narrow_and_large_archive(self):
        # Default accept policy is 'better', scope is 'envelope', pad is 0.25.
        default_cb = EmptySpaceMutation(self.bounds)
        self.assertEqual(default_cb.accept, "better")
        self.assertEqual(default_cb.scope, "envelope")
        self.assertEqual(default_cb.envelope_pad, 0.25)

        # Adaptive scope stays in envelope for 2 failed events, escalates to global, then resets.
        cb_adapt = EmptySpaceMutation(
            self.bounds,
            trigger=PeriodicTrigger(interval=1, warmup=0),
            scope="adaptive",
            seed=0,
        )
        tight_pop = 0.5 + 0.01 * np.random.default_rng(7).standard_normal((12, 3))
        flat_sc = np.full(12, 10.0)
        cb_adapt(0, flat_sc, tight_pop)  # event 1 (envelope)
        self.assertEqual(cb_adapt._failed_envelope_events, 0)
        cb_adapt(1, flat_sc, tight_pop)  # event 2 -> failed=1 (still envelope)
        self.assertEqual(cb_adapt._failed_envelope_events, 1)
        cb_adapt(2, flat_sc, tight_pop)  # event 3 -> failed=2 (global escape)
        self.assertEqual(cb_adapt._failed_envelope_events, 2)
        cb_adapt(3, flat_sc, tight_pop)  # event 4 -> resets to 0 (back to envelope)
        self.assertEqual(cb_adapt._failed_envelope_events, 0)
        cb_adapt(4, flat_sc - 5.0, tight_pop)  # improvement resets counter
        self.assertEqual(cb_adapt._failed_envelope_events, 0)

        # Shared utils.select_anchors validation & edge cases + oblesa anchor thinning.
        for kw in ({"max_anchors": 1}, {"max_anchors": 4, "elite_ratio": 1.0}, {"max_anchors": 4, "p": 0.0}):
            with self.assertRaises(ValueError):
                utils.select_anchors(self.pop, self.scores, self.bounds, **kw)  # type: ignore[reportArgumentType]
        zero_b = np.array([[1.0, 1.0]] * 3)
        np.testing.assert_array_equal(
            utils.select_anchors(self.pop, np.full(12, np.nan), zero_b, 4),
            np.arange(4),
        )
        mixed_sc = self.scores.copy()
        mixed_sc[0] = np.nan
        self.assertEqual(utils.select_anchors(self.pop, mixed_sc, self.bounds, 5).size, 5)
        ob_pop = init.oblesa(
            _sphere, self.bounds, n_pop=8, anchors=8, elite_ratio=0.5, seed=0
        )
        self.assertEqual(ob_pop.shape, (8, 3))
        for bad_ob in ({"anchors": 1}, {"elite_ratio": 1.0}):
            with self.assertRaises(ValueError):
                init.oblesa(_sphere, self.bounds, n_pop=8, **bad_ob)  # type: ignore[reportArgumentType]

        # All dimensions fixed -> _n_free == 0, pop_spread == 0.0, returns None.
        fixed_bounds = np.array([[0.5, 0.5], [1.0, 1.0]])
        fixed_pop = np.tile([0.5, 1.0], (4, 1))
        cb_fixed = self._cb(bounds=fixed_bounds)
        self.assertIsNone(cb_fixed(0, np.arange(4.0), fixed_pop))
        self.assertEqual(cb_fixed.pop_spread, 0.0)

        # Single-row population -> n_new < 1, returns None.
        cb_one = self._cb()
        self.assertIsNone(cb_one(0, np.array([1.0]), self.pop[:1]))
        self.assertEqual(cb_one.pop_spread, 0.0)

        # All identical rows -> archive _size < 2, returns None.
        cb_dup = self._cb()
        dup_pop = np.repeat(self.pop[:1], 5, axis=0)
        self.assertIsNone(cb_dup(0, np.ones(5), dup_pop))

        # All non-finite scores -> still places candidates with fitness=None.
        cb_nan = self._cb(fraction=0.25)
        out_nan = _edited(cb_nan(0, np.full(12, np.nan), self.pop))
        self.assertEqual(out_nan.shape, self.pop.shape)
        self.assertTrue(np.all(np.isfinite(out_nan)))

        # Narrow envelope fallback + <2 archive points inside envelope fallback.
        cb_env = self._cb(fraction=0.25, scope="envelope", envelope_pad=0.0)
        # Seed archive far away from 0.5, then collapse population onto 0.5.
        far = np.full((4, 3), 0.1) + 1e-3 * np.arange(4)[:, None]
        cb_env._archive(far, np.ones(4))
        tight = np.full((6, 3), 0.5)
        tight[0, 0] = 0.5 + 1e-15
        box = cb_env._active_box(tight)
        np.testing.assert_array_equal(box[1], cb_env._free_bounds[1])
        # Directly check _candidates fallback when <2 archived rows lie in envelope.
        cb_env2 = self._cb(fraction=0.25, scope="envelope", envelope_pad=0.0)
        cb_env2._archive(far, np.ones(4))
        near = np.full((6, 3), 0.9) + 1e-4 * np.arange(6)[:, None]
        cand = cb_env2._candidates(near, np.arange(6.0), 2)
        self.assertEqual(cand.shape, (2, 3))

        # Large archive (n > max_pool=1024) exercises random candidate subsampling.
        rng = np.random.default_rng(9)
        big_pop = rng.uniform(0.0, 1.0, (1100, 3))
        cb_big = self._cb(
            trigger=PeriodicTrigger(interval=100, warmup=100),
            anchors=20,
            elite_ratio=0.3,
        )
        cb_big(0, _sphere(big_pop), big_pop)
        idx = cb_big._sample_anchors(cb_big.archive_f)
        self.assertEqual(idx.size, 20)
        self.assertEqual(len(set(idx.tolist())), 20)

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
        # The replaced members are paid for with the last epochs, not on top.
        self.assertEqual(sum(calls), 16 + 40 * 16 + cb.replaced - 16 * -(-cb.replaced // 16))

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


class _DummyOptimizer(Optimizer):
    def _generate_offspring(self, epoch: int) -> np.ndarray:
        del epoch
        return self.pop.copy()

    def _selection(self, offspring: np.ndarray, offspring_scores: np.ndarray):
        self.pop = offspring
        self.scores = offspring_scores

    def _update_best(self, epoch: int):
        del epoch
        finite = np.isfinite(self.scores)
        if np.any(finite):
            idx = int(np.flatnonzero(finite)[np.argmin(self.scores[finite])])
            if self.scores[idx] < self.best_score:
                self.best_score = float(self.scores[idx])
                self.best_pos = self.pop[idx].copy()


class TestOptimizerCallbackProtocol(unittest.TestCase):
    def setUp(self):
        self.bounds = np.array([[-5.0, 5.0], [-5.0, 5.0]])
        self.init_pop = np.array([[2.0, 2.0], [3.0, 3.0], [4.0, 4.0], [5.0, 5.0]])

    def test_shape_mismatch_raises(self):
        def bad_cb(epoch, scores, pop):
            del epoch, scores, pop
            return CallbackResult(population=np.zeros((2, 2)))

        opt = _DummyOptimizer(
            _sphere, self.bounds, population=self.init_pop.copy(), n_iter=2, callback=bad_cb
        )
        with self.assertRaises(ValueError):
            opt.optimize()

    def test_accept_better_commits_improvements_and_reverts_inplace_rejects(self):
        # Row 0 improves (to optimum 0.3, 0.3); row 1 worsens (to 5.0, 5.0)
        # while mutating `pop` in-place; row 2 replaces a NaN score.
        def mixed_cb(epoch, scores, pop):
            del scores
            if epoch == 0:
                pop[0] = [0.3, 0.3]  # strictly better
                pop[1] = [5.0, 5.0]  # strictly worse (must be rejected & reverted!)
                pop[2] = [1.0, 1.0]  # replaces NaN score (must be accepted!)
                return CallbackResult(population=pop, accept="better")
            return None

        opt = _DummyOptimizer(
            _sphere, self.bounds, population=self.init_pop.copy(), n_iter=1, callback=mixed_cb
        )
        opt.scores[2] = np.nan
        opt.optimize()
        np.testing.assert_allclose(opt.pop[0], [0.3, 0.3])
        np.testing.assert_allclose(opt.pop[1], [3.0, 3.0])
        np.testing.assert_allclose(opt.pop[2], [1.0, 1.0])
        self.assertAlmostEqual(opt.best_score, 0.0)

    def test_callback_result_stop_with_edit_and_count_epochs(self):
        counter = CountEpochs()

        def edit_and_stop(epoch, scores, pop):
            del scores
            if epoch == 1:
                edited = pop.copy()
                edited[0] = [0.3, 0.3]
                return CallbackResult(stop=True, population=edited, accept="better")
            return None

        opt = _DummyOptimizer(
            _sphere,
            self.bounds,
            population=self.init_pop.copy(),
            n_iter=10,
            callback=[edit_and_stop, counter],
        )
        _, score = opt.optimize()
        self.assertAlmostEqual(score, 0.0)
        # Stopped during epoch 1 before counter ran on epoch 1.
        self.assertEqual(counter.epoch, 1)

    @mock.patch("pyBlindOpt.optimizer.tqdm.tqdm")
    def test_verbose_postfix_updates_after_callback_mutation(self, mock_tqdm):
        mock_pbar = mock.MagicMock()
        mock_pbar.__iter__.return_value = [0]
        mock_tqdm.return_value = mock_pbar

        def inject_optimum(epoch, scores, pop):
            del epoch, scores
            edited = pop.copy()
            edited[0] = [0.3, 0.3]
            return CallbackResult(population=edited, accept="better")

        opt = _DummyOptimizer(
            _sphere,
            self.bounds,
            population=self.init_pop.copy(),
            n_iter=1,
            callback=inject_optimum,
            verbose=True,
        )
        opt.optimize()
        mock_pbar.set_postfix.assert_called_with(best_score=f"{opt.best_score:.6e}")


if __name__ == "__main__":
    unittest.main()
