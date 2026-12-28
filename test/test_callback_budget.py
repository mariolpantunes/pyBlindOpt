"""Callbacks report evaluations, and the optimizer pays for them with epochs."""

import unittest

import numpy as np
from test_optimizer_contract import BOUNDS, DIM, N_POP, OPTIMIZERS, _Recorder

import pyBlindOpt.callback as cb
from pyBlindOpt.de import DifferentialEvolution
from pyBlindOpt.gwo import GWO
from pyBlindOpt.hc import HillClimbing

N_ITER = 60


def _rows(rec):
    return sum(len(x) for x in rec.x)


class _Spend:
    """Spends `n_evals` evaluations at the given epochs and changes nothing."""

    def __init__(self, objective, n_evals, at):
        self.objective, self.n_evals, self.at = objective, n_evals, at
        self.epochs = 0

    def __call__(self, epoch, scores, population):
        self.epochs = epoch + 1
        if epoch not in self.at:
            return None
        self.objective(np.full((self.n_evals, DIM), 2.0))
        return cb.CallbackResult(n_evals=self.n_evals)


def _run(cls, kwargs, n_evals=0, at=()):
    rec = _Recorder()
    spend = _Spend(rec, n_evals, at)
    opt = cls(rec, BOUNDS, n_pop=N_POP, n_iter=N_ITER, seed=1, callback=spend, **kwargs)
    opt.optimize()
    return rec, spend, opt


class TestBudget(unittest.TestCase):
    def test_every_optimizer_stays_inside_its_budget(self):
        for label, cls, kwargs in OPTIMIZERS:
            with self.subTest(optimizer=label):
                plain, _, _ = _run(cls, kwargs)
                paid, _, _ = _run(cls, kwargs, n_evals=5 * N_POP, at=(10, 25))
                # CS and HHO draw their cost per epoch, so theirs is an estimate.
                slack = 2 * N_POP if label in ("cs", "hho") else 0
                self.assertLessEqual(_rows(paid), _rows(plain) + slack)
                self.assertGreater(_rows(paid), _rows(plain) - 4 * N_POP - slack)

    def test_run_is_unchanged_until_the_first_charge(self):
        for label, cls, kwargs in OPTIMIZERS:
            with self.subTest(optimizer=label):
                plain, _, _ = _run(cls, kwargs)
                paid, _, _ = _run(cls, kwargs, n_evals=N_POP, at=(10,))
                a, b = np.vstack(plain.x), np.vstack(paid.x)
                first = int(np.argmax(np.all(b == 2.0, axis=1)))
                self.assertGreater(first, 10 * 4)
                np.testing.assert_array_equal(a[:first], b[:first])

    def test_a_started_epoch_is_paid_in_full_once(self):
        for n_evals, at, lost in ((1, (5,), 1), (N_POP, (5,), 1), (N_POP + 1, (5,), 2),
                                  (N_POP // 2, (5, 9), 1), (N_POP // 2, (5, 9, 12), 2), (0, (5,), 0)):
            with self.subTest(n_evals=n_evals, at=at):
                _, spend, opt = _run(HillClimbing, {}, n_evals, at)
                self.assertEqual(spend.epochs, N_ITER - lost)
                self.assertEqual(opt.n_iter, N_ITER - lost)

    def test_overspending_ends_the_run_after_the_current_epoch(self):
        _, spend, _ = _run(HillClimbing, {}, 1000 * N_POP, (7,))
        self.assertEqual(spend.epochs, 8)

    def test_optimizer_evaluations_of_an_edit_are_charged(self):
        def edit(full):
            def callback(epoch, scores, population):
                if epoch != 3:
                    return None
                out = population.copy()
                out[:2] = 1.0
                return cb.CallbackResult(population=out, full_batch=full)
            return callback

        for full in (False, True):
            rec = _Recorder()
            HillClimbing(rec, BOUNDS, n_pop=N_POP, n_iter=20, seed=1, callback=edit(full)).optimize()
            self.assertEqual(_rows(rec), 21 * N_POP - (0 if full else N_POP - 2))

    def test_gwo_decay_still_reaches_its_end(self):
        _, _, opt = _run(GWO, {}, 10 * N_POP, (20,))
        self.assertAlmostEqual(opt.a, 2 * (1 - (N_ITER - 11) / (N_ITER - 10)))

    def test_history_has_one_row_per_epoch_run(self):
        opt = HillClimbing(_Recorder(), BOUNDS, n_pop=N_POP, n_iter=20, seed=1, debug=True, verbose=True,
                           callback=lambda e, s, p: cb.CallbackResult(n_evals=4 * N_POP) if e == 2 else None)
        history = opt.optimize()[2]
        self.assertEqual(len(history[0]), 16)
        self.assertTrue(np.all(np.isfinite(history[1])))

    def test_lshade_schedule_is_replayed_exactly(self):
        sizes = []
        opt = DifferentialEvolution(_Recorder(), BOUNDS, n_pop=30, n_iter=50, seed=1, policy="lshade",
                                    callback=lambda e, s, p: sizes.append(len(p)))
        opt.optimize()
        # The callback sees the size after the epoch, which is the next one's cost.
        self.assertEqual([opt._epoch_evals(e) for e in range(1, 50)], sizes[:-1])
        self.assertLess(sizes[-1], 30)

    def test_policy_target_may_be_undecided(self):
        opt = DifferentialEvolution(_Recorder(), BOUNDS, n_pop=30, n_iter=5, seed=1, policy="lshade")
        opt._initialize()
        self.assertEqual(opt._epoch_evals(3), 30)


class TestScoredEdit(unittest.TestCase):
    def _run(self, callback):
        rec = _Recorder()
        opt = HillClimbing(rec, BOUNDS, n_pop=N_POP, n_iter=6, seed=1, callback=callback)
        return rec, opt, opt.optimize()

    def test_scores_are_used_and_never_evaluated_again(self):
        def callback(epoch, scores, population):
            if epoch != 5:
                return None
            out, new = population.copy(), np.full(N_POP, np.nan)
            out[3], new[3] = 0.0, -50.0
            return cb.CallbackResult(population=out, scores=new)

        rec, opt, (pos, score) = self._run(callback)
        self.assertEqual(_rows(rec), 7 * N_POP)
        self.assertEqual(score, -50.0)
        np.testing.assert_array_equal(pos, np.zeros(DIM))
        self.assertTrue(np.all(np.isfinite(opt.scores)))

    def test_better_keeps_only_improving_rows(self):
        def callback(epoch, scores, population):
            if epoch != 5:
                return None
            out = population.copy()
            out[:3] = 4.0
            population[:] = 1.0  # an in-place edit leaves no trace
            return cb.CallbackResult(population=out, accept="better",
                                     scores=np.array([-50.0, 1e9, np.nan] + [0.0] * (N_POP - 3)))

        _, opt, _ = self._run(callback)
        self.assertEqual(np.flatnonzero(np.all(opt.pop == 4.0, axis=1)).tolist(), [0])
        self.assertFalse(np.any(np.all(opt.pop == 1.0, axis=1)))
        self.assertEqual(opt.scores[0], -50.0)

    def test_scores_outside_the_bounds_are_refused(self):
        with self.assertRaisesRegex(ValueError, "outside the bounds"):
            self._run(lambda e, s, p: cb.CallbackResult(population=p + 100.0, scores=s))

    def test_invalid_results(self):
        with self.assertRaises(ValueError):
            cb.CallbackResult(n_evals=-1)
        with self.assertRaises(ValueError):
            cb.CallbackResult(scores=np.zeros(3))
        with self.assertRaises(ValueError):
            cb.CallbackResult(population=np.zeros((4, 2)), scores=np.zeros(3))


if __name__ == "__main__":
    unittest.main()
