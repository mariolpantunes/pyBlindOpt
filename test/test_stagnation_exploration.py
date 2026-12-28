import typing
import unittest

import numpy as np
from test_optimizer_contract import OPTIMIZERS

import pyBlindOpt.callback as callback
import pyBlindOpt.init as init
from pyBlindOpt.callback import CallbackResult, ProgressTrigger, StagnationExploration
from pyBlindOpt.hc import HillClimbing
from pyBlindOpt.solutions import SolutionTracker
from pyBlindOpt.transforms import IdentityTransform

BOUNDS = np.array([[-5.0, 5.0]] * 4)
N_POP = 20


class _Objective:
    def __init__(self):
        self.sizes = []

    def __call__(self, x):
        x = np.atleast_2d(x)
        self.sizes.append(len(x))
        return 40 + np.sum((x - 1.3) ** 2 - 10 * np.cos(2 * np.pi * (x - 1.3)), axis=1)


def _always(epoch, fitness, population):
    return True


def _filled(objective, bounds=BOUNDS, n=300, **kwargs):
    """Callback with a tracker that holds clustered solutions, and a population."""
    x = np.clip(np.random.default_rng(0).normal(1.0, 0.8, (n, len(bounds))), bounds[:, 0], bounds[:, 1])
    f = objective(x)
    tracker = SolutionTracker(bounds, seed=0)
    tracker.add(x, f)
    kwargs = {"trigger": _always, "seed": 1, **kwargs}
    return StagnationExploration(objective, bounds, solutions=tracker, **kwargs), x[:N_POP], f[:N_POP]


class TestProgressTrigger(unittest.TestCase):
    pop = np.zeros((3, 2))

    def _fired(self, best, **kwargs):
        trigger = ProgressTrigger(**kwargs)
        return [t for t, b in enumerate(best) if trigger(t, np.array([np.nan, b, b + 1.0]), self.pop)]

    def test_fires_on_a_stall_and_waits_a_window(self):
        best = np.concatenate((np.linspace(100, 0, 31), np.zeros(40)))
        fired = self._fired(best, window=10)
        self.assertEqual(fired[0], 40)
        self.assertTrue(np.all(np.diff(fired) == 10))

    def test_is_silent_while_progress_is_steady(self):
        self.assertEqual(self._fired(np.exp(-0.05 * np.arange(200)), window=10), [])

    def test_offset_and_scale_do_not_matter(self):
        best = np.concatenate((np.linspace(100, 0, 31), np.zeros(40)))
        self.assertEqual(self._fired(best, window=10), self._fired(1e4 + 1e-3 * best, window=10))

    def test_needs_two_windows_and_finite_scores(self):
        self.assertEqual(self._fired([1.0] * 10, window=5), [])
        self.assertEqual(self._fired([1.0] * 11, window=5), [10])
        self.assertEqual(self._fired([np.inf] * 30, window=5), [])
        self.assertEqual(self._fired([np.nan] * 30, window=5), [])

    def test_memory_is_bounded(self):
        trigger = ProgressTrigger(5)
        for t in range(500):
            trigger(t, np.array([1.0 / (t + 1)]), self.pop)
        self.assertLessEqual(len(trigger._best), 11)

    def test_rejects_bad_arguments(self):
        with self.assertRaises(ValueError):
            ProgressTrigger(0)
        with self.assertRaises(ValueError):
            ProgressTrigger(ratio=-1.0)


class TestEvent(unittest.TestCase):
    def test_replaces_the_worst_with_scored_points(self):
        objective = _Objective()
        explore, pop, scores = _filled(objective)
        before = pop.copy()
        result = explore(0, scores, pop)
        assert isinstance(result, CallbackResult)
        assert result.population is not None and result.scores is not None
        np.testing.assert_array_equal(pop, before)
        changed = np.any(result.population != pop, axis=1)
        np.testing.assert_array_equal(np.sort(np.argsort(scores)[10:]), np.flatnonzero(changed))
        np.testing.assert_allclose(result.scores, objective(result.population))
        self.assertEqual(objective.sizes[1:3], [N_POP, N_POP])
        self.assertEqual((result.n_evals, explore.n_evals, explore.events), (40, 40, 1))
        self.assertEqual(explore.solutions.n_evals, 340)

    def test_parts_stay_on_their_side_of_the_elite_box(self):
        for share, n_inside in ((0.0, 0), (0.5, 10), (1.0, 20)):
            with self.subTest(exploit_fraction=share):
                explore, _, _ = _filled(_Objective(), exploit_fraction=share, n_batches=1)
                f = explore.solutions.scores
                elites = explore.solutions.positions[np.argsort(f, kind="stable")[:30]]
                parts = explore._candidates(N_POP)
                x = np.vstack([p for p, _ in parts])
                inside = np.all((x >= elites.min(axis=0)) & (x <= elites.max(axis=0)), axis=1)
                self.assertEqual(int(inside.sum()), n_inside)
                self.assertTrue(np.all(inside[:n_inside]))

    def test_each_part_keeps_its_share_of_the_replaced_rows(self):
        explore, pop, scores = _filled(_Objective(), exploit_fraction=0.9)
        elites = explore.solutions.positions[np.argsort(explore.solutions.scores)[:30]]
        result = explore(0, scores, pop)
        assert result is not None and result.population is not None
        new = result.population[np.argsort(scores)[10:]]
        # The elite box may grow in the second batch, never in the first.
        outside = ~np.all((new >= elites.min(axis=0)) & (new <= elites.max(axis=0)), axis=1)
        self.assertGreaterEqual(int(outside.sum()), 1)

    def test_fixed_dimension_and_failed_scores(self):
        bounds = np.array([[-5.0, 5.0], [2.0, 2.0], [-5.0, 5.0]])
        explore, pop, scores = _filled(_Objective(), bounds)
        scores = scores.copy()
        scores[4] = np.nan
        result = explore(0, scores, pop)
        assert result is not None and result.population is not None
        self.assertTrue(np.all(result.population[:, 1] == 2.0))
        self.assertTrue(np.any(result.population[4] != pop[4]))

    def test_all_dimensions_fixed(self):
        bounds = np.array([[1.0, 1.0], [2.0, 2.0]])
        explore, pop, scores = _filled(_Objective(), bounds)
        result = explore(0, scores, pop)
        assert result is not None and result.population is not None
        np.testing.assert_array_equal(result.population, pop)

    def test_uniform_engine_is_a_drop_in_null(self):
        explore, pop, scores = _filled(_Objective(), engine=init.uniform_engine)
        self.assertIsNotNone(explore(0, scores, pop))

    def test_does_not_fire_without_room(self):
        explore, pop, scores = _filled(_Objective(), max_evals=339)
        self.assertIsNone(explore(0, scores, pop))
        explore, pop, scores = _filled(_Objective(), max_evals=340)
        self.assertIsNotNone(explore(0, scores, pop))
        explore, pop, scores = _filled(_Objective())
        self.assertIsNone(explore(0, scores[:3], pop[:3]))

    def test_mode_selects_the_box(self):
        for mode, share, n_inside in (("exploration", 0.0, 0), ("both", 0.5, 10), ("exploitation", 1.0, 20)):
            with self.subTest(mode=mode):
                explore, _, _ = _filled(_Objective(), mode=mode, n_batches=1)
                same, _, _ = _filled(_Objective(), exploit_fraction=share, n_batches=1)
                f = explore.solutions.scores
                elites = explore.solutions.positions[np.argsort(f, kind="stable")[:30]]
                x = np.vstack([p for p, _ in explore._candidates(N_POP)])
                inside = np.all((x >= elites.min(axis=0)) & (x <= elites.max(axis=0)), axis=1)
                self.assertEqual(int(inside.sum()), n_inside)
                np.testing.assert_array_equal(x, np.vstack([p for p, _ in same._candidates(N_POP)]))

    def test_mode_takes_a_transform_only_with_the_elite_box(self):
        even = IdentityTransform()
        for mode in ("both", "exploitation"):
            explore, pop, scores = _filled(_Objective(), mode=mode, transform=even)
            self.assertIs(explore.transform, even)
            self.assertIsNotNone(explore(0, scores, pop))
        with self.assertRaisesRegex(ValueError, "elite box"):
            _filled(_Objective(), mode="exploration", transform=even)

    def test_every_option_changes_the_result(self):
        """No argument is accepted and then ignored."""
        def run(**kwargs):
            explore, pop, scores = _filled(_Objective(), **kwargs)
            result = explore(0, scores, pop)
            assert result is not None and result.population is not None
            return result.population

        options: list[dict[str, typing.Any]] = [
            {"mode": "exploration"}, {"mode": "exploitation"}, {"exploit_fraction": 0.2},
            {"keep_fraction": 0.8}, {"min_keep": 15}, {"elite_fraction": 0.5}, {"min_elites": 100},
            {"transform": IdentityTransform()}, {"n_batches": 1}, {"fitness_weight": 0.0},
            {"selection": "maximin"}, {"selection": "probabilistic"}, {"diversity_weight": 0.9},
            {"k_cand": 4}, {"p": 0.5}, {"search_mode": "radius", "radius": 0.05}, {"radius_target": 3},
            {"anchors": 32}, {"anchors": 32, "elite_ratio": 0.0}, {"engine": init.uniform_engine},
        ]
        seen = [run()]
        np.testing.assert_array_equal(seen[0], run())
        for kwargs in options:
            with self.subTest(**kwargs):
                new = run(**kwargs)
                self.assertFalse(any(np.array_equal(new, old) for old in seen))
                seen.append(new)

    def test_name_of_0_8_0_still_works(self):
        self.assertIs(callback.GuidedRestart, StagnationExploration)

    def test_rejects_bad_arguments(self):
        bad: list[dict[str, typing.Any]] = [
            {"keep_fraction": 0.0}, {"exploit_fraction": 1.5}, {"elite_fraction": 0.0},
            {"mode": "restart"}, {"mode": "exploitation", "exploit_fraction": 0.5},
            {"min_keep": 0}, {"min_elites": 1}, {"selection": "typo"},
            {"n_batches": 0}, {"accept": "sometimes"},
        ]
        for kwargs in bad:
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                StagnationExploration(_Objective(), BOUNDS, **kwargs)
        for bounds in (np.zeros(3), np.array([[1.0, 0.0]])):
            with self.assertRaises(ValueError):
                StagnationExploration(_Objective(), bounds)


class TestInLoop(unittest.TestCase):
    def _run(self, cls, kwargs, shared, seed=1, trigger=None):
        objective = _Objective()
        tracker = SolutionTracker(BOUNDS, seed=0) if shared else None
        explore = StagnationExploration(objective, BOUNDS, solutions=tracker, seed=2,
                                trigger=trigger or ProgressTrigger(8, ratio=0.5))
        result = cls(objective, BOUNDS, n_pop=N_POP, n_iter=60, seed=seed, solutions=tracker,
                     callback=explore, **kwargs).optimize()
        return objective, explore, result

    def test_every_optimizer_runs_with_it(self):
        events = 0
        for label, cls, kwargs in OPTIMIZERS:
            for shared in (True, False):
                with self.subTest(optimizer=label, shared=shared):
                    _, explore, (pos, score) = self._run(cls, kwargs, shared)
                    self.assertAlmostEqual(float(_Objective()(pos)[0]), score)
                    events += explore.events
        self.assertGreater(events, 2 * len(OPTIMIZERS))

    def test_budget_and_batches(self):
        objective, explore, _ = self._run(HillClimbing, {}, True)
        self.assertGreater(explore.events, 0)
        self.assertEqual(set(objective.sizes), {N_POP})
        self.assertEqual(sum(objective.sizes), 61 * N_POP)

    def test_is_reproducible(self):
        a, b = (self._run(HillClimbing, {}, True)[2] for _ in range(2))
        np.testing.assert_array_equal(a[0], b[0])

    def test_generation_ignores_its_own_evaluations(self):
        seen = []

        def trigger(epoch, fitness, population):
            seen.append(epoch)
            return epoch == 5

        for shared in (True, False):
            seen.clear()
            self._run(HillClimbing, {}, shared, trigger=trigger)
            self.assertEqual(seen, list(range(seen[0], seen[0] + len(seen))))

    def test_unfilled_tracker_is_reported(self):
        objective, tracker = _Objective(), SolutionTracker(BOUNDS)
        explore = StagnationExploration(objective, BOUNDS, solutions=tracker)
        with self.assertRaisesRegex(RuntimeError, "SolutionTracker"):
            HillClimbing(objective, BOUNDS, n_pop=N_POP, n_iter=5, seed=1, callback=explore).optimize()


if __name__ == "__main__":
    unittest.main()
