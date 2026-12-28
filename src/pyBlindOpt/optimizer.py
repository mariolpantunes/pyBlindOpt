
"""
Base Optimizer Architecture.

Defines the abstract base class `Optimizer` which implements the Template Method
design pattern for population-based meta-heuristics. It handles common infrastructure:
* Random Number Generation (Seeding)
* Caching (Joblib)
* Bound Constraints
* Callback execution
* History logging
"""


import abc
import collections.abc
import logging
import tempfile

import joblib
import numpy as np
import tqdm

import pyBlindOpt.callback as callback
import pyBlindOpt.init as init
import pyBlindOpt.utils as utils
from pyBlindOpt.solutions import SolutionTracker

logger = logging.getLogger(__name__)


class Optimizer(abc.ABC):
    """
    Abstract Base Class for optimization algorithms.

    Encapsulates the standard optimization loop:
    Initialize -> Loop [ Update Params -> Generate -> Select -> Update Best -> Callbacks ]
    """

    def __init__(
        self,
        objective: collections.abc.Callable,
        bounds: np.ndarray,
        *,
        population: np.ndarray | None = None,
        callback: "list[collections.abc.Callable] | collections.abc.Callable | None" = None,
        n_iter: int = 100,
        n_pop: int = 10,
        n_jobs: int = 1,
        cached: bool = False,
        debug: bool = False,
        verbose: bool = False,
        seed: int | np.random.Generator | utils.Sampler | None = None,
        solutions: SolutionTracker | None = None,
    ):
        """
        Initializes the optimizer infrastructure.

        Args:
            objective: Target function.
            bounds: Search space constraints.
            n_iter: Max epochs. Evaluations spent by callbacks are paid with
                the last ones, see `_charge`.
            n_pop: Population size.
            cached: Enable disk caching for objective.
            solutions: Tracker that receives every solution this optimizer
                evaluates, rejected offspring included. Share it with the
                initializer and with callbacks that read it.
        """
        self.solutions = solutions
        self.objective = objective
        self.bounds = bounds
        self.n_iter = n_iter
        self.n_pop = n_pop
        self.n_jobs = n_jobs
        self.cached = cached
        self.debug = debug
        self.verbose = verbose

        # 1. Setup Random Generator
        self.rng = self._check_random_state(seed)

        # 2. Setup Caching
        self.memory = None
        self.objective_cache = objective
        if self.cached:
            location = tempfile.gettempdir()
            self.memory = joblib.Memory(location, verbose=0)
            self.objective_cache = self.memory.cache(objective)

        # 3. Initialize Population
        self._init_population(population, seed)

        # 4. Initial Evaluation
        self.scores = self.evaluate(self.pop)

        # 5. Global Best Tracking (Subclasses must update these)
        self.best_pos = None
        self.best_score = np.inf

        # Callback evaluations that no epoch has paid for yet
        self._debt = 0.0

        # 6. Setup History & Callbacks
        self.history = np.zeros((n_iter, 3)) if debug else None

        if callback is None:
            self.callbacks = []
        elif isinstance(callback, collections.abc.Sequence):
            self.callbacks = callback
        else:
            self.callbacks = [callback]

    def _check_random_state(self, seed):
        if isinstance(seed, utils.Sampler):
            return seed.rng
        elif isinstance(seed, np.random.Generator):
            return seed
        else:
            return np.random.default_rng(seed)

    def _init_population(self, population, seed):
        if population is None:
            sampler = (
                seed
                if isinstance(seed, utils.Sampler)
                else utils.RandomSampler(self.rng)
            )
            self.pop = init.get_initial_population(self.n_pop, self.bounds, sampler)
        else:
            self.pop = np.clip(population, self.bounds[:, 0], self.bounds[:, 1])
            self.n_pop = self.pop.shape[0]

    def evaluate(self, population: np.ndarray) -> np.ndarray:
        """
        Wrapper for objective function evaluation.

        Handles parallelization and caching logic via `utils.compute_objective`.
        """
        scores = utils.compute_objective(population, self.objective_cache, self.n_jobs)
        if self.solutions is not None:
            self.solutions.add(population, scores)
        return scores

    def _check_bounds(self, population: np.ndarray) -> np.ndarray:
        """
        Clamps solution values to the defined search space bounds.
        """
        return np.clip(population, self.bounds[:, 0], self.bounds[:, 1])

    def _process_callbacks(self, epoch: int) -> tuple[bool, bool]:
        """
        Runs the callbacks, commits their edits and charges their evaluations.

        Returns:
            stop_signal (bool): If True, aborts the loop.
            population_changed (bool): If True, indicates a callback modified the population.
        """
        population_changed = False

        for c in self.callbacks:
            before = self.pop.copy()
            res = c(epoch, self.scores, self.pop)

            if isinstance(res, np.ndarray):
                res = callback.CallbackResult(population=res)
            if isinstance(res, callback.CallbackResult):
                self._charge(epoch, res.n_evals)
                if res.population is not None:
                    population_changed |= self._commit_edit(epoch, before, res)
                stop = res.stop
            else:
                stop = isinstance(res, (bool, np.bool_)) and bool(res)

            if stop:
                return True, population_changed

        return False, population_changed

    def _commit_edit(
        self, epoch: int, before: np.ndarray, edit: callback.CallbackResult
    ) -> bool:
        """
        Applies a population edit made by a callback.

        Args:
            epoch (int): Current iteration.
            before (np.ndarray): The population the callback was given.
            edit (CallbackResult): Its result, with a population.

        Returns:
            bool: True if at least one row was replaced.
        """
        new_pop = edit.population
        assert new_pop is not None
        if new_pop.shape != before.shape:
            raise ValueError(
                f"Callback changed pop shape {before.shape}->{new_pop.shape}"
            )
        rows = np.flatnonzero(np.any(new_pop != before, axis=1))
        if rows.size == 0:
            return False

        points = self._check_bounds(new_pop[rows])
        if edit.scores is not None:
            if not np.array_equal(points, new_pop[rows]):
                raise ValueError("Callback returned scores for points outside the bounds")
            scores = np.asarray(edit.scores, dtype=float)[rows]
        elif edit.full_batch:
            batch = before.copy()
            batch[rows] = points
            scores = self.evaluate(batch)[rows]
            self._charge(epoch, before.shape[0])
        else:
            scores = self.evaluate(points)
            self._charge(epoch, rows.size)

        # A callback may have edited `self.pop` in place. Going back to the
        # copy leaves no trace of the rows that are not committed.
        self.pop = before
        if edit.accept == "better":
            old = self.scores[rows]
            better = np.isfinite(scores) & (~np.isfinite(old) | (scores < old))
            rows, points, scores = rows[better], points[better], scores[better]
            if rows.size == 0:
                return False
        self.pop[rows] = points
        self.scores[rows] = scores
        self._on_population_edit(rows)
        return True

    def _epoch_evals(self, epoch: int) -> float:
        """
        Hook: objective evaluations that generation `epoch` costs.

        Override it in an algorithm that does not evaluate exactly one
        population per generation, so callback evaluations buy the right number
        of epochs. An expected value is fine when the cost is random.
        """
        del epoch
        return self.n_pop

    def _charge(self, epoch: int, n_evals: int) -> None:
        """
        Pays for `n_evals` callback evaluations by removing the last epochs.

        A run of `n_iter` epochs is a budget of evaluations, and callbacks spend
        from the same budget. A part of an epoch costs the whole epoch, and what
        is left of it counts towards the next charge. `n_iter` itself shrinks,
        so a schedule that reads it (the decay in GWO) still reaches its end.

        Args:
            epoch (int): Current iteration; it is never removed.
            n_evals (int): Evaluations to pay for.
        """
        self._debt += n_evals
        while self._debt > 0 and self.n_iter > epoch + 1:
            self._debt -= self._epoch_evals(self.n_iter - 1)
            self.n_iter -= 1

    def _update_history(self, epoch: int):
        """
        Logs metrics (Best, Mean, Max) if `debug=True`.
        """
        if self.debug and self.history is not None:
            self.history[epoch, 0] = self.best_score
            self.history[epoch, 1] = np.mean(self.scores)
            self.history[epoch, 2] = np.max(self.scores)

    def cleanup(self):
        """
        Resource cleanup (e.g., clearing Joblib memory cache).
        """
        if self.cached and self.memory is not None:
            self.memory.clear(warn=False)

    def _format_result(self, current_epoch: int):
        """
        Formats the final return value (tuple structure).
        """
        if self.debug and self.history is not None:
            actual_hist = self.history[: current_epoch + 1]
            return (
                self.best_pos,
                self.best_score,
                (actual_hist[:, 0], actual_hist[:, 1], actual_hist[:, 2]),
            )
        else:
            return self.best_pos, self.best_score

    def _initialize(self):
        """
        Hook: Run once before the main loop starts (e.g., initial leader finding).
        """

    def _update_iter_params(self, epoch: int):
        """
        Hook: Update internal params based on current epoch (e.g., inertia, temperature).
        """

    def _on_population_edit(self, rows: np.ndarray):
        """
        Hook: a callback has just replaced the individuals at `rows`.

        `self.pop[rows]` and `self.scores[rows]` already hold the new points.
        Override it in an algorithm that keeps state *per individual* (a
        personal best, a velocity, a failure count), which would otherwise
        still describe the individual that was removed. Rows that the callback
        proposed but the optimizer rejected are not reported.

        Args:
            rows (np.ndarray): Indices of the committed rows.
        """

    @abc.abstractmethod
    def _generate_offspring(self, epoch: int) -> np.ndarray:
        """
        Abstract Hook: Generate new candidate solutions for the next step.
        """

    @abc.abstractmethod
    def _selection(self, offspring: np.ndarray, offspring_scores: np.ndarray):
        """
        Abstract Hook: Determine which solutions survive to the next generation.
        """

    @abc.abstractmethod
    def _update_best(self, epoch: int):
        """
        Abstract Hook: Update `best_pos` and `best_score` from the population.

        Called once before the loop (`epoch = -1`), after every selection, and
        again after a callback edited the population. Two rules keep the
        returned result correct:

        * the best may only improve, since a callback is free to replace the
          individual that holds it with a worse one;
        * it must be read from state that a callback edit reaches, so from
          `pop` and `scores`, or from state that `_on_population_edit` updates.

        Args:
            epoch (int): Current iteration, or -1 for the initial population.
        """

    def _evolve_once(self, epoch: int):
        """One generation: build offspring, evaluate them, select survivors.

        Extracted from `optimize` so a subclass can change *how many* batches
        a generation costs without reimplementing the whole loop. CoDE is the
        reason: it builds three trial vectors per individual and keeps the best
        of each triple, which is three evaluations per generation rather than
        one.

        A subclass that overrides this must keep every `evaluate` call to one
        population's worth of individuals. Batches are not an implementation
        detail here -- pyBlindOpt drives live agents whose engine requires all
        of them connected for a batch, so three batches of `n_pop` is a
        supported shape and one batch of `3 * n_pop` is not.

        Args:
            epoch (int): The current generation index.
        """
        offspring = self._generate_offspring(epoch)
        offspring = self._check_bounds(offspring)
        offspring_scores = self.evaluate(offspring)
        self._selection(offspring, offspring_scores)

    def optimize(self) -> tuple:
        """
        Runs the search and returns the best solution found.

        This is the Template Method: the loop below is fixed, and each
        algorithm supplies its own `_generate_offspring`, `_selection`,
        `_update_best` and `_update_iter_params`. One generation is

        1. update per-epoch parameters (a decaying step, a temperature);
        2. generate offspring, clip to bounds, evaluate;
        3. select survivors;
        4. update the incumbent best;
        5. run callbacks, which may stop the run or edit the population, and
           whose evaluations are paid with the last epochs of the run;
        6. append to `history`.

        A callback that edits the population triggers an immediate
        re-evaluation of the incumbent, so an injected solution is visible to
        the next generation rather than one generation later.

        `cleanup` runs in a `finally`, so the joblib cache directory is
        released even if the objective raises.

        Returns:
            tuple: `(best_position, best_score)`, or
            `(best_position, best_score, history)` when the optimizer was
            constructed with `debug=True`.
        """
        self._initialize()

        # Initial Best/Leader update before loop starts
        self._update_best(epoch=-1)

        epoch = 0
        try:
            # 1. Assign the tqdm iterator to a variable
            pbar = tqdm.tqdm(range(self.n_iter), disable=not self.verbose)

            for epoch in pbar:
                # 1. Update params (e.g., decay 'a')
                self._update_iter_params(epoch)

                # 2-3. Generate, evaluate, select.
                self._evolve_once(epoch)

                # 4. Update Best/Leaders
                self._update_best(epoch)

                # 2. Update the progress bar postfix
                if self.verbose:
                    # Formatting to scientific notation (.3e)
                    # keeps the UI clean and prevents the progress bar from jittering.
                    pbar.set_postfix(best_score=f"{self.best_score:.3e}")

                # 5. Callbacks
                stop_signal, population_changed = self._process_callbacks(epoch)

                # If callback mutated population, re-evaluate leaders immediately
                if population_changed:
                    self._update_best(epoch)
                    # 3. Re-update the postfix if a callback improved the score
                    if self.verbose:
                        pbar.set_postfix(best_score=f"{self.best_score:.6e}")

                # 6. Logging
                self._update_history(epoch)

                # Callback evaluations may have used up the remaining epochs
                pbar.total = self.n_iter
                if stop_signal or epoch + 1 >= self.n_iter:
                    break
        finally:
            self.cleanup()

        return self._format_result(epoch)
