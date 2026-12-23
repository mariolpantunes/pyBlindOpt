"""Every optimizer honours the contract of the `Optimizer` template method.

The base class promises callers and callbacks four things that a subclass can
break without raising anything:

* the returned best is the best point that was ever evaluated;
* `scores[i]` is always the objective at `pop[i]`, inside the bounds;
* a population edit made by a callback reaches the incumbent at once;
* state a subclass keeps *per individual* follows such an edit.

PSO broke the last two (its incumbent was read from the personal bests, which
an edit never touched), GWO and EGWO broke the first (the incumbent was
overwritten by the current leader, even a worse one), and ABC broke the first
and the last (a source could be abandoned before it was recorded, and an edited
source kept the failure count of the one it replaced).
"""

import typing
import unittest

import numpy as np

import pyBlindOpt.callback as cb
from pyBlindOpt.abc_opt import ArtificialBeeColony
from pyBlindOpt.aca import AndeanCondorAlgorithm
from pyBlindOpt.cs import CuckooSearch
from pyBlindOpt.de import Adaptation, DifferentialEvolution
from pyBlindOpt.egwo import EGWO
from pyBlindOpt.fa import FireflyAlgorithm
from pyBlindOpt.ga import GeneticAlgorithm
from pyBlindOpt.gwo import GWO
from pyBlindOpt.hba import HoneyBadgerAlgorithm
from pyBlindOpt.hc import HillClimbing
from pyBlindOpt.hho import HarrisHawksOptimization
from pyBlindOpt.pso import ParticleSwarmOptimization
from pyBlindOpt.rs import RandomSearch
from pyBlindOpt.sa import SimulatedAnnealing

DIM = 4
N_POP = 12
BOUNDS = np.array([[-5.0, 5.0]] * DIM)

#: `(label, class, extra keyword arguments)` for every optimizer, with one row
#: per DE policy because each keeps different state.
OPTIMIZERS: list[tuple[str, type, dict]] = [
    ("abc", ArtificialBeeColony, {}),
    ("abc-limit1", ArtificialBeeColony, {"limit": 1}),
    ("aca", AndeanCondorAlgorithm, {}),
    ("cs", CuckooSearch, {}),
    ("egwo", EGWO, {}),
    ("fa", FireflyAlgorithm, {}),
    ("ga", GeneticAlgorithm, {}),
    ("ga-no-elitism", GeneticAlgorithm, {"elitism": 0}),
    ("gwo", GWO, {}),
    ("hba", HoneyBadgerAlgorithm, {}),
    ("hc", HillClimbing, {}),
    ("hho", HarrisHawksOptimization, {}),
    ("pso", ParticleSwarmOptimization, {}),
    ("rs", RandomSearch, {}),
    ("sa", SimulatedAnnealing, {}),
    *((f"de-{policy}", DifferentialEvolution, {"policy": policy}) for policy in Adaptation),
]


class _Recorder:
    """Shifted sphere with a hole at the origin that nothing finds by chance."""

    def __init__(self):
        self.x: list[np.ndarray] = []
        self.f: list[np.ndarray] = []

    @staticmethod
    def value(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        return np.sum((x - 1.3) ** 2, axis=1) - 100.0 * np.all(x == 0.0, axis=1)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = self.value(x)
        self.x.append(np.array(x))
        self.f.append(out)
        return out

    @property
    def best(self) -> float:
        return float(np.min(np.concatenate(self.f)))


def _edit(rows, value: float, at: int, accept: typing.Literal["always", "better"] = "always",
          stop: bool = False):
    """Callback that sets `rows` to `value` once, at epoch `at`."""

    def callback(epoch, scores, population):
        if epoch != at:
            return None
        edited = population.copy()
        edited[rows] = value
        return cb.CallbackResult(population=edited, accept=accept, stop=stop)

    return callback


class TestOptimizerContract(unittest.TestCase):
    def _assert_best_is_best_evaluated(self, opt, rec):
        pos, score = opt.optimize()[:2]
        self.assertEqual(score, rec.best)
        self.assertEqual(float(rec.value(pos)[0]), score)

    def test_returns_the_best_point_ever_evaluated(self):
        for label, cls, kwargs in OPTIMIZERS:
            with self.subTest(optimizer=label):
                for seed in range(5):
                    rec = _Recorder()
                    opt = cls(rec, BOUNDS, n_pop=N_POP, n_iter=30, seed=seed, **kwargs)
                    self._assert_best_is_best_evaluated(opt, rec)

    def test_edit_to_worse_points_never_loses_the_best(self):
        """A restart of the whole population must not cost the incumbent."""
        for label, cls, kwargs in OPTIMIZERS:
            with self.subTest(optimizer=label):
                rec = _Recorder()
                opt = cls(rec, BOUNDS, n_pop=N_POP, n_iter=12, seed=1,
                          callback=_edit(slice(None), -5.0, at=10), **kwargs)
                self._assert_best_is_best_evaluated(opt, rec)

    def test_injected_best_is_returned(self):
        for accept in ("always", "better"):
            for label, cls, kwargs in OPTIMIZERS:
                with self.subTest(optimizer=label):
                    rec = _Recorder()
                    opt = cls(rec, BOUNDS, n_pop=N_POP, n_iter=10, seed=1,
                              callback=_edit(0, 0.0, at=5, accept=accept, stop=True),
                              **kwargs)
                    _, score = opt.optimize()
                    self.assertLess(score, 0.0)
                    self.assertEqual(score, rec.best)

    def test_scores_match_population_inside_bounds_every_epoch(self):
        for label, cls, kwargs in OPTIMIZERS:
            with self.subTest(optimizer=label):
                rec = _Recorder()

                def check(epoch, scores, population):
                    np.testing.assert_array_equal(scores, _Recorder.value(population))

                edit = _edit(slice(3, 7), 9.0, at=4)      # out of bounds on purpose
                cls(rec, BOUNDS, n_pop=N_POP, n_iter=15, seed=2,
                    callback=[check, edit, check], **kwargs).optimize()
                seen = np.vstack(rec.x)
                self.assertTrue(np.all((seen >= -5.0) & (seen <= 5.0)))


class TestEditHook(unittest.TestCase):
    """`_on_population_edit` is told exactly which rows were committed."""

    class _Spy(HillClimbing):
        def _initialize(self):
            self.edits = []

        def _on_population_edit(self, rows):
            self.edits.append((rows.tolist(), self.pop[rows].copy(), self.scores[rows].copy()))

    def _run(self, *callbacks):
        opt = self._Spy(_Recorder(), BOUNDS, n_pop=N_POP, n_iter=8, seed=3, callback=list(callbacks))
        opt.optimize()
        return opt.edits

    def test_reports_committed_rows_after_the_commit(self):
        edits = self._run(_edit([2, 5], 4.0, at=3))
        self.assertEqual(len(edits), 1)
        rows, pop, scores = edits[0]
        self.assertEqual(rows, [2, 5])
        np.testing.assert_array_equal(pop, np.full((2, DIM), 4.0))
        np.testing.assert_array_equal(scores, _Recorder.value(pop))

    def test_rejected_rows_are_not_reported(self):
        def one_good_one_bad(epoch, scores, population):
            if epoch != 3:
                return None
            edited = population.copy()
            edited[1] = 0.0          # the hole: accepted
            edited[4] = -5.0         # the far corner: rejected
            return cb.CallbackResult(population=edited, accept="better")

        self.assertEqual([rows for rows, _, _ in self._run(one_good_one_bad)], [[1]])
        self.assertEqual(self._run(_edit([4], -5.0, at=3, accept="better")), [])

    def test_each_callback_is_reported_separately(self):
        edits = self._run(_edit([0], 4.0, at=3), _edit([6], 3.0, at=3))
        self.assertEqual([rows for rows, _, _ in edits], [[0], [6]])


class TestPerIndividualState(unittest.TestCase):
    def _pso(self, callback, n_iter=8):
        opt = ParticleSwarmOptimization(_Recorder(), BOUNDS, n_pop=N_POP, n_iter=n_iter,
                                        seed=4, callback=callback)
        opt.optimize()
        return opt

    def test_pso_edited_particle_restarts_from_the_new_point(self):
        opt = self._pso(_edit([0, 3], 4.5, at=5, stop=True))
        for row in (0, 3):
            np.testing.assert_array_equal(opt.pbest[row], np.full(DIM, 4.5))
            np.testing.assert_array_equal(opt.v[row], np.zeros(DIM))
        np.testing.assert_array_equal(opt.pbest_scores, _Recorder.value(opt.pbest))
        self.assertTrue(np.all(opt.v[1] != 0.0))

    def test_pso_rejected_edit_leaves_the_particle_alone(self):
        plain = self._pso(lambda e, s, p: e == 5)
        edited = self._pso(_edit([0, 3], -5.0, at=5, accept="better", stop=True))
        np.testing.assert_array_equal(plain.pbest, edited.pbest)
        np.testing.assert_array_equal(plain.v, edited.v)

    def test_gwo_leaders_follow_the_population_not_the_incumbent(self):
        """After a restart the pack is led by wolves it still contains."""
        for cls in (GWO, EGWO):
            with self.subTest(optimizer=cls.__name__):
                opt = cls(_Recorder(), BOUNDS, n_pop=N_POP, n_iter=8, seed=4,
                          callback=_edit(slice(None), 4.0, at=5, stop=True))
                _, best = opt.optimize()
                np.testing.assert_array_equal(opt.alpha_pos, np.full(DIM, 4.0))
                self.assertLess(best, opt.alpha_score)

    def test_abc_edited_source_starts_with_no_failures(self):
        opt = ArtificialBeeColony(_Recorder(), BOUNDS, n_pop=N_POP, n_iter=30, seed=4,
                                  callback=_edit([2], 4.0, at=25, stop=True))
        opt.optimize()
        self.assertEqual(opt.trials[2], 0)
        self.assertGreater(int(opt.trials.sum()), 0)


if __name__ == "__main__":
    unittest.main()
