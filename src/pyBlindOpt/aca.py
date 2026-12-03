"""
Andean Condor Algorithm (ACA).

This module implements the continuous-domain Andean Condor Algorithm proposed by
Boris Almonacid and Ricardo Soto (2018) and extended to continuous optimization
by Almonacid (2019), using box-normalized multiscale intensification steps so
the operator is scale-invariant across arbitrary search bounds.

**Mechanism:**
At each generation, condors are ranked by ascending objective value. The top
fraction `dp` is assigned to **intensification** (local multiscale coordinate
perturbation) and the rest to **exploration** (uniform resampling of
$\\max(1, \\lfloor D / 2 \\rfloor)$ coordinates). Each individual's status is
then inverted independently with probability `pc`, followed by per-individual
greedy acceptance.

**Batch-Size Contract:**
Every generation evaluates exactly one batch of `n_pop` offspring, strictly
satisfying `pyBlindOpt`'s fixed `n_pop` batch evaluation invariant.
"""

from __future__ import annotations

import collections.abc
import logging

import numpy as np

import pyBlindOpt.utils as utils
from pyBlindOpt.optimizer import Optimizer

logger = logging.getLogger(__name__)

#: Default multiscale perturbation amplitudes as fractions of each dimension's
#: box width `(UB - LB)`. On a width-100 domain (`[-50, 50]`), these reproduce
#: the published `(30, 5, 1, 0.05)` scales `(\alpha, \beta, \gamma, \varepsilon)`.
DEFAULT_SCALES: tuple[float, ...] = (0.3, 0.05, 0.01, 0.0005)


class AndeanCondorAlgorithm(Optimizer):
    """
    Andean Condor Algorithm (ACA) Optimizer.

    Combines rank-based intensification/exploration partitioning (`dp`, `pc`),
    multiscale single-coordinate refinement, half-vector uniform exploration,
    and per-individual greedy acceptance.
    """

    @utils.inherit_docs(Optimizer)
    def __init__(
        self,
        objective: collections.abc.Callable,
        bounds: np.ndarray,
        dp: float = 0.5,
        pc: float = 0.2,
        scales: collections.abc.Sequence[float] = DEFAULT_SCALES,
        **kwargs,
    ):
        """
        Args:
            dp (float): Distribution parameter in $[0, 1]$ — fraction of
                top-ranked individuals assigned to intensification before
                stochastic inversion. Default ``0.5``.
            pc (float): Probability in $[0, 1]$ of flipping an individual's
                intensification/exploration status each epoch. Default ``0.2``.
            scales (Sequence[float]): Positive multiscale perturbation
                fractions of box width `(UB - LB)` sampled uniformly during
                intensification. Default ``(0.3, 0.05, 0.01, 0.0005)``.
        """
        if not 0.0 <= dp <= 1.0:
            raise ValueError(f"dp must be in [0, 1], got {dp}")
        if not 0.0 <= pc <= 1.0:
            raise ValueError(f"pc must be in [0, 1], got {pc}")
        scales_arr = np.asarray(scales, dtype=float)
        if scales_arr.ndim != 1 or scales_arr.size < 1 or np.any(scales_arr <= 0.0):
            raise ValueError("scales must be a non-empty 1D sequence of positive numbers")

        self.dp = float(dp)
        self.pc = float(pc)
        self.scales = tuple(float(s) for s in scales_arr)
        self._scales_arr = scales_arr
        super().__init__(objective=objective, bounds=bounds, **kwargs)

    def _initialize(self):
        """No extra state required beyond base population initialization."""

    def _update_iter_params(self, epoch: int):
        """ACA is stationary across epochs."""

    def _update_best(self, epoch: int):
        """Updates the global best solution from the current population."""
        best_idx = int(np.argmin(self.scores))
        if self.scores[best_idx] < self.best_score:
            self.best_score = self.scores[best_idx]
            self.best_pos = self.pop[best_idx].copy()

    def _generate_offspring(self, epoch: int) -> np.ndarray:
        """Generates one `n_pop`-row batch via intensification and exploration."""
        n_pop, n_dim = self.pop.shape
        lower = self.bounds[:, 0]
        upper = self.bounds[:, 1]
        width = upper - lower

        # 1. Rank ascending (minimization) and assign status with stochastic flip.
        order = np.argsort(self.scores, kind="stable")
        ranks = np.empty(n_pop, dtype=int)
        ranks[order] = np.arange(n_pop)
        intensify = (ranks / n_pop) < self.dp
        if self.pc > 0.0:
            intensify = np.logical_xor(intensify, self.rng.random(n_pop) < self.pc)

        offspring = self.pop.copy()

        # 2a. Intensification: perturb one random coordinate at a random scale.
        idx_t = np.flatnonzero(intensify)
        if idx_t.size > 0:
            coords = self.rng.integers(0, n_dim, size=idx_t.size)
            theta = self.rng.integers(0, self._scales_arr.size, size=idx_t.size)
            amp = self._scales_arr[theta] * width[coords]
            offspring[idx_t, coords] += self.rng.uniform(-amp, amp)

        # 2b. Exploration: uniformly resample max(1, floor(D/2)) coordinates.
        idx_f = np.flatnonzero(~intensify)
        if idx_f.size > 0:
            n_reset = max(1, n_dim // 2)
            cols = np.argpartition(
                self.rng.random((idx_f.size, n_dim)), n_reset - 1, axis=1
            )[:, :n_reset]
            offspring[idx_f[:, None], cols] = self.rng.uniform(lower[cols], upper[cols])

        return offspring

    def _selection(self, offspring: np.ndarray, offspring_scores: np.ndarray):
        """Per-individual greedy acceptance (keeps equal or better candidates)."""
        improved = offspring_scores <= self.scores
        self.pop[improved] = offspring[improved]
        self.scores[improved] = offspring_scores[improved]


def andean_condor_algorithm(
    objective: collections.abc.Callable,
    bounds: np.ndarray,
    dp: float = 0.5,
    pc: float = 0.2,
    scales: collections.abc.Sequence[float] = DEFAULT_SCALES,
    **kwargs,
) -> tuple:
    """
    Functional interface for running the Andean Condor Algorithm (ACA).

    Args:
        objective (Callable): Function to minimize.
        bounds (np.ndarray): Search space bounds, shape `(D, 2)`.
        dp (float): Intensification rank threshold in $[0, 1]$.
        pc (float): Status inversion probability in $[0, 1]$.
        scales (Sequence[float]): Box-relative multiscale step amplitudes.

    Returns:
        tuple: `(best_position, best_score)` or
        `(best_position, best_score, history)` when `debug=True`.
    """
    optimizer = AndeanCondorAlgorithm(
        objective=objective,
        bounds=bounds,
        dp=dp,
        pc=pc,
        scales=scales,
        **kwargs,
    )
    return optimizer.optimize()
