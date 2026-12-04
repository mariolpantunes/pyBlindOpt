
"""
Optimization Callback Utilities.

Provides ready-to-use callbacks that can be injected into the `Optimizer` loop
to modify behavior (e.g., Early Stopping).
"""


import collections.abc
import dataclasses
import typing

import ess  # type: ignore[reportMissingImports]
import numpy as np

#: Trigger callable deciding whether an action callback should fire at `epoch`.
Trigger = collections.abc.Callable[[int, np.ndarray, np.ndarray], bool]

#: Callback callable accepted by `Optimizer`.
Callback = collections.abc.Callable[
    [int, np.ndarray, np.ndarray], "bool | np.ndarray | CallbackResult | None"
]


@dataclasses.dataclass(frozen=True)
class CallbackResult:
    """Structured return value for optimizer callbacks.

    Replaces the ad-hoc ``bool | np.ndarray | None`` return convention whenever a
    callback needs to control *how* population edits are evaluated or accepted.

    Attributes:
        stop: If ``True``, abort the optimization loop after applying any edit.
        population: Optional replacement population of shape ``(n_pop, D)``.
        accept: ``'always'`` commits every changed row unconditionally;
            ``'better'`` commits only rows whose evaluated score strictly
            improves on the previous score (or replaces a non-finite score).
        full_batch: If ``True``, evaluate the full ``n_pop`` population rather
            than only the changed rows, preserving the strict ``n_pop`` batch
            invariant for live neuro-evolution objectives.
    """

    stop: bool = False
    population: np.ndarray | None = None
    accept: typing.Literal["always", "better"] = "always"
    full_batch: bool = False

    def __post_init__(self) -> None:
        if self.accept not in ("always", "better"):
            raise ValueError(f"accept must be 'always' or 'better', got {self.accept!r}")


class PeriodicTrigger:
    """Fires every `interval` epochs starting at `warmup`."""

    def __init__(self, interval: int = 10, *, warmup: int = 0) -> None:
        if interval < 1:
            raise ValueError(f"interval must be at least 1, got {interval}")
        if warmup < 0:
            raise ValueError(f"warmup must be at least 0, got {warmup}")
        self.interval = int(interval)
        self.warmup = int(warmup)

    def __call__(self, epoch: int, fitness: np.ndarray, population: np.ndarray) -> bool:
        del fitness, population
        return epoch >= self.warmup and (epoch - self.warmup) % self.interval == 0


class ProbabilisticTrigger:
    """Fires independently with `probability` per epoch after `warmup` and `cooldown`."""

    def __init__(
        self,
        probability: float = 0.1,
        *,
        warmup: int = 1,
        cooldown: int = 0,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        if not 0.0 < probability <= 1.0:
            raise ValueError(f"probability must be in (0, 1], got {probability}")
        if warmup < 0:
            raise ValueError(f"warmup must be at least 0, got {warmup}")
        if cooldown < 0:
            raise ValueError(f"cooldown must be at least 0, got {cooldown}")
        self.probability = float(probability)
        self.warmup = int(warmup)
        self.cooldown = int(cooldown)
        self.rng = np.random.default_rng(seed)
        self._last_fired = -10**9

    def __call__(self, epoch: int, fitness: np.ndarray, population: np.ndarray) -> bool:
        del fitness, population
        if epoch < self.warmup or epoch - self._last_fired < self.cooldown:
            return False
        if self.rng.random() < self.probability:
            self._last_fired = epoch
            return True
        return False


class StagnationTrigger:
    """Fires when the best finite score stalls for `patience` consecutive epochs."""

    def __init__(
        self,
        patience: int = 10,
        *,
        min_delta: float = 1e-6,
        warmup: int = 1,
        cooldown: int = 5,
    ) -> None:
        if patience < 1:
            raise ValueError(f"patience must be at least 1, got {patience}")
        if min_delta < 0.0:
            raise ValueError(f"min_delta must be non-negative, got {min_delta}")
        if warmup < 0:
            raise ValueError(f"warmup must be at least 0, got {warmup}")
        if cooldown < 0:
            raise ValueError(f"cooldown must be at least 0, got {cooldown}")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.warmup = int(warmup)
        self.cooldown = int(cooldown)
        self._best_score = np.inf
        self.stagnation = 0
        self._last_fired = -10**9

    def __call__(self, epoch: int, fitness: np.ndarray, population: np.ndarray) -> bool:
        del population
        scores = np.asarray(fitness, dtype=float)
        finite = np.isfinite(scores)
        if finite.any():
            current_best = float(np.min(scores[finite]))
            tol = (
                self.min_delta * max(1.0, abs(self._best_score))
                if np.isfinite(self._best_score)
                else 0.0
            )
            if current_best < self._best_score - tol:
                self._best_score = current_best
                self.stagnation = 0
            else:
                self.stagnation += 1
        else:
            self.stagnation += 1

        if (
            epoch >= self.warmup
            and epoch - self._last_fired >= self.cooldown
            and self.stagnation >= self.patience
        ):
            self._last_fired = epoch
            self.stagnation = 0
            return True
        return False


class EarlyStopping:
    """
    Target-based Early Stopping.

    Stops the optimization process immediately once a solution with fitness
    below a specific `threshold` is found.

    **Condition:**
    $$ f(x_{best}) < \\text{threshold} $$
    """

    def __init__(self, threshold: float = 0.0) -> None:
        """
        Args:
            threshold (float): The target fitness value.
        """
        self.epoch = 0
        self.threshold = float(threshold)

    def __call__(
        self, epoch: int, fitness: np.ndarray, population: np.ndarray
    ) -> bool:
        """
        Checks the stop condition.

        Returns:
            bool: True if stop condition is met, False otherwise.
        """
        del population
        self.epoch = epoch
        scores = np.asarray(fitness, dtype=float)
        valid = scores[~np.isnan(scores)]
        # If all values are NaN, or the best fitness hits the threshold, stop.
        return bool(valid.size == 0 or float(np.min(valid)) < self.threshold)


class PatienceStopping:
    """
    Stagnation-based Early Stopping.

    Stops the optimization if the global best score does not improve by at least
    `min_delta` for `patience` consecutive epochs.

    **Analogy:**
    Giving up after trying for N days without making any meaningful progress.
    """

    def __init__(
        self, patience: int = 10, min_delta: float = 1e-6, percentage: bool = False
    ) -> None:
        """
        Args:
            patience: Number of epochs to wait without improvement.
            min_delta: Minimum change to qualify as an improvement.
            percentage: If True, `min_delta` is treated as a fractional percentage
                        (e.g., 0.01 for 1% improvement) relative to the best score.
        """
        if patience < 1:
            raise ValueError(f"patience must be at least 1, got {patience}")
        if min_delta < 0.0:
            raise ValueError(f"min_delta must be non-negative, got {min_delta}")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.percentage = bool(percentage)
        self.wait = 0
        self.best_score = np.inf
        self.epoch = 0

    def __call__(self, epoch: int, fitness: np.ndarray, population: np.ndarray) -> bool:
        """
        Updates internal counter and checks stop condition.

        Returns:
            bool: True if patience is exhausted.
        """
        del population
        self.epoch = epoch
        scores = np.asarray(fitness, dtype=float)
        valid = scores[~np.isnan(scores)]

        # If the entire population failed (all NaNs), treat it as stagnation.
        if valid.size == 0:
            self.wait += 1
            return self.wait >= self.patience

        current_best = float(np.min(valid))

        # Calculate the required threshold for improvement.
        if self.percentage and np.isfinite(self.best_score):
            # Require an improvement of min_delta * |best_score|.
            threshold = self.best_score - (abs(self.best_score) * self.min_delta)
        elif np.isfinite(self.best_score):
            threshold = self.best_score - self.min_delta
        else:
            threshold = self.best_score

        # Check for improvement.
        if current_best < threshold:
            self.best_score = current_best
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                return True

        return False


class CountEpochs:
    """
    Epoch Counter.

    A simple utility to track the actual number of epochs executed (useful when
    early stopping is involved).
    """

    def __init__(self) -> None:
        self.epoch = 0

    def __call__(
        self, epoch: int, fitness: np.ndarray, population: np.ndarray
    ) -> None:
        """
        Increments internal epoch counter.
        """
        del fitness, population
        self.epoch = epoch + 1


class ClampBounds:
    """
    Population Constraint Callback.

    A population modification callback that forcibly clips out-of-bounds
    particles back into the defined search bounds. Returns ``None`` when the
    population is already feasible (zero allocation), or a
    :class:`CallbackResult` when at least one coordinate is clipped.

    **Action:**
    $$ x_{i,d} = \\max(\\min(x_{i,d}, upper_d), lower_d) $$
    """

    def __init__(
        self,
        bounds: np.ndarray,
        *,
        trigger: Trigger | None = None,
        full_batch: bool = False,
    ) -> None:
        """
        Args:
            bounds (np.ndarray): The min/max bounds matrix, shape $(d, 2)$.
            trigger (Trigger | None): Optional trigger gating when clamping
                runs. ``None`` (default) checks every epoch.
            full_batch (bool): Forwarded in :class:`CallbackResult`; when
                ``True``, `Optimizer` evaluates the full ``n_pop`` batch.
        """
        arr = np.asarray(bounds, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"bounds must have shape (d, 2), got {arr.shape}")
        if np.any(arr[:, 0] > arr[:, 1]):
            raise ValueError("bounds lower values must not exceed upper values")
        self.bounds = arr
        self._lo = arr[:, 0]
        self._hi = arr[:, 1]
        self.trigger = trigger
        self.full_batch = bool(full_batch)

    def __call__(
        self, epoch: int, fitness: np.ndarray, population: np.ndarray
    ) -> CallbackResult | None:
        """
        Clips out-of-bounds coordinates and returns a structured `CallbackResult`,
        or ``None`` when all individuals are already inside `bounds`.
        """
        if self.trigger is not None and not self.trigger(epoch, fitness, population):
            return None
        if not (np.any(population < self._lo) or np.any(population > self._hi)):
            return None
        clipped = np.clip(population, self._lo, self._hi)
        return CallbackResult(
            population=clipped,
            accept="always",
            full_batch=self.full_batch,
        )


class EmptySpaceMutation:
    """
    Replaces the worst members by points that ESS places in unexplored space.

    **Every epoch** the callback archives unique evaluated points (positions
    and scores) and tracks generic optimization-progress signals: stagnation
    epochs since the last best-score improvement and normalized population
    spread in search space.

    **At a mutation event** (decided by the composable `trigger`, defaulting to
    `StagnationTrigger(patience=10, min_delta=1e-6, warmup=1, cooldown=5)`), it
    builds a stratified anchor set from the archive (thinned elite anchors for
    ESS's `InverseDistance` fitness terrain plus farthest-point coverage anchors
    for fair repulsion) and asks `ess.esa` for $m$ points to replace the $m$
    worst members. The best members are never touched.

    **Callback API & Batch Contract (SPEC):** Returns a :class:`CallbackResult`
    without evaluating the candidates directly. By default `accept='better'`
    commits only probes that improve on the replaced member's score (zero extra
    evaluations), and `full_batch=False` re-evaluates only the $m$ changed rows
    (pass `full_batch=True` when the objective requires strict `n_pop` batches,
    e.g. live neuro-evolution servers; see `SPEC.md`).

    **Action:** with stratified anchors $A_s \\subseteq A$ and worst members $W$,
    $$ W \\leftarrow \\mathrm{esa}(A_s, n=m, \\mathrm{fitness}=f(A_s)) $$
    """

    def __init__(
        self,
        bounds: np.ndarray,
        *,
        fraction: float = 0.2,
        trigger: Trigger | None = None,
        scope: typing.Literal["global", "envelope", "adaptive"] = "adaptive",
        envelope_pad: float = 0.5,
        accept: typing.Literal["always", "better"] = "better",
        full_batch: bool = False,
        fitness_weight: float = 0.5,
        adaptive_weight: bool = True,
        anchors: int | None = None,
        elite_ratio: float = 0.5,
        log_dims: np.ndarray | None = None,
        p: float = 1.0,
        search_mode: str = "auto",
        radius: float | None = None,
        radius_target: int | None = None,
        k_cand: int = 64,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """
        Args:
            bounds (np.ndarray): The min/max bounds matrix, shape $(d, 2)$.
            fraction (float): Share of the population replaced per event, in
                $(0, 1)$; at least one member, never the best.
            trigger (Trigger | None): Composable trigger callable
                ``(epoch, fitness, population) -> bool``. ``None`` (default)
                uses ``StagnationTrigger(patience=10, cooldown=5, warmup=1)``.
            scope (str): ESS placement domain: ``'global'``, ``'envelope'``,
                or ``'adaptive'`` (default).
            envelope_pad (float): Fractional padding added to each side of the
                population bounding box in ``'envelope'`` / ``'adaptive'``
                scope, non-negative. Default ``0.5``.
            accept (str): Callback acceptance policy forwarded in
                :class:`CallbackResult`: ``'always'`` or ``'better'``.
            full_batch (bool): Forwarded in :class:`CallbackResult`; when
                ``True``, `Optimizer` evaluates the full ``n_pop`` batch.
            fitness_weight (float): Weight of the ESS fitness terrain
                (`ess.esa` ``fitness_weight``), at least 0; ``0.0`` disables
                guidance and runs pure repulsion. Default ``0.5``.
            adaptive_weight (bool): When ``True``, damps `fitness_weight`
                when normalized population spread collapses below 5%.
            anchors (int | None): Maximum archived points handed to ESS per
                event. ``None`` (default) auto-sizes to
                ``max(64, min(256, 4 * d_free))``.
            elite_ratio (float): Fraction of anchors allocated to thinned
                top-scoring points for fitness-field estimation, in $[0, 1)$.
                Default ``0.5``.
            log_dims (np.ndarray | None): Boolean mask of positive dimensions
                placed in log space.
            p (float): Exponent of the toroidal $L^p$ metric in $(0, 1]$.
            search_mode (str): ESS neighbour mode: ``'auto'``, ``'k_nn'`` or
                ``'radius'``.
            radius (float | None): Normalized ESS interaction radius in
                $(0, 1]$, or ``None`` to derive it.
            radius_target (int | None): Target neighbour count for a derived
                radius.
            k_cand (int): Candidates per placement (`ess.esa` ``init_pool``).
            seed (int | np.random.Generator | None): Source of randomness.

        Raises:
            ValueError: If an argument is outside its valid range or a
                `log_dims` dimension is not strictly positive.
        """
        if not 0.0 < fraction < 1.0:
            raise ValueError(f"fraction must be in (0, 1), got {fraction}")
        if scope not in ("global", "envelope", "adaptive"):
            raise ValueError(
                f"scope must be 'global', 'envelope' or 'adaptive', got {scope!r}"
            )
        if envelope_pad < 0.0:
            raise ValueError(f"envelope_pad must be non-negative, got {envelope_pad}")
        if accept not in ("always", "better"):
            raise ValueError(f"accept must be 'always' or 'better', got {accept!r}")
        if fitness_weight < 0.0:
            raise ValueError(
                f"fitness_weight must be non-negative, got {fitness_weight}"
            )
        if anchors is not None and anchors < 2:
            raise ValueError(f"anchors must be at least 2, got {anchors}")
        if not 0.0 <= elite_ratio < 1.0:
            raise ValueError(f"elite_ratio must be in [0, 1), got {elite_ratio}")
        if not 0.0 < p <= 1.0:
            raise ValueError(f"p must be in (0, 1], got {p}")
        if search_mode not in ("auto", "k_nn", "radius"):
            raise ValueError(
                f"search_mode must be 'auto', 'k_nn' or 'radius', got {search_mode!r}"
            )
        if radius is not None and not 0.0 < radius <= 1.0:
            raise ValueError(f"radius must be in (0, 1], got {radius}")
        if radius_target is not None and radius_target < 1:
            raise ValueError(
                f"radius_target must be at least 1, got {radius_target}"
            )
        if k_cand < 1:
            raise ValueError(f"k_cand must be at least 1, got {k_cand}")

        arr = np.array(bounds, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"bounds must have shape (d, 2), got {arr.shape}")
        if np.any(arr[:, 0] > arr[:, 1]):
            raise ValueError("bounds lower values must not exceed upper values")
        self.bounds = arr
        self.fraction = float(fraction)
        self.trigger: Trigger = StagnationTrigger() if trigger is None else trigger
        self.scope = scope
        self.envelope_pad = float(envelope_pad)
        self.accept: typing.Literal["always", "better"] = accept
        self.full_batch = bool(full_batch)
        self.fitness_weight = float(fitness_weight)
        self.adaptive_weight = bool(adaptive_weight)
        self.anchors = anchors
        self.elite_ratio = float(elite_ratio)
        n_dim = self.bounds.shape[0]
        mask = (
            np.zeros(n_dim, dtype=bool)
            if log_dims is None
            else np.asarray(log_dims, dtype=bool)
        )
        if mask.shape != (n_dim,):
            raise ValueError(
                f"log_dims shape {mask.shape} does not match bounds dim {n_dim}"
            )
        if np.any(self.bounds[mask, 0] <= 0):
            raise ValueError("log_dims needs strictly positive bounds")
        self.log_dims = mask
        self.p = float(p)
        self.search_mode = search_mode
        self.radius = radius
        self.radius_target = radius_target
        self.k_cand = int(k_cand)
        self.rng = np.random.default_rng(seed)

        # ESS divides by the box width, so fixed parameters stay out of it.
        self.free = self.bounds[:, 1] > self.bounds[:, 0]
        self._n_free = int(self.free.sum())
        self.search_bounds = self._to_search(self.bounds.T).T
        self._free_bounds = self.search_bounds[self.free]
        self._free_width = self._free_bounds[:, 1] - self._free_bounds[:, 0]

        # Amortized O(1) doubling archive buffer (avoids O(T^2) vstack copies).
        self._cap = 128
        self._size = 0
        self._buf_x = np.empty((self._cap, self._n_free), dtype=float)
        self._buf_f = np.empty(self._cap, dtype=float)
        self._seen: set[bytes] = set()

        self.pop_spread = 1.0
        self.events = 0
        self.replaced = 0
        self.last_stats: dict | None = None

    @property
    def archive_x(self) -> np.ndarray:
        """Archived positions in free search coordinates, shape $(N, D_{free})$."""
        return self._buf_x[: self._size]

    @property
    def archive_f(self) -> np.ndarray:
        """Archived objective values, shape $(N,)$."""
        return self._buf_f[: self._size]

    def _to_search(self, x: np.ndarray) -> np.ndarray:
        """Maps positions to the space ESS works in."""
        out = np.array(x, dtype=float)
        if np.any(self.log_dims):
            out[..., self.log_dims] = np.log(out[..., self.log_dims])
        return out

    def _from_search(self, x: np.ndarray) -> np.ndarray:
        """Maps positions back from the space ESS works in."""
        out = np.array(x, dtype=float)
        if np.any(self.log_dims):
            out[..., self.log_dims] = np.exp(out[..., self.log_dims])
        return out

    def _archive(self, population: np.ndarray, scores: np.ndarray) -> None:
        """Adds rows not seen before to the amortized doubling archive."""
        rows = []
        for i in range(population.shape[0]):
            key = population[i].tobytes()
            if key not in self._seen:
                self._seen.add(key)
                rows.append(i)
        if not rows:
            return
        positions = self._to_search(population[rows])[:, self.free]
        new_count = len(rows)
        needed = self._size + new_count
        if needed > self._cap:
            new_cap = max(self._cap * 2, needed)
            new_x = np.empty((new_cap, self._n_free), dtype=float)
            new_f = np.empty(new_cap, dtype=float)
            new_x[: self._size] = self._buf_x[: self._size]
            new_f[: self._size] = self._buf_f[: self._size]
            self._buf_x = new_x
            self._buf_f = new_f
            self._cap = new_cap
        end = self._size + new_count
        self._buf_x[self._size : end] = positions
        self._buf_f[self._size : end] = scores[rows]
        self._size = end

    def _update_spread(self, population: np.ndarray) -> None:
        """Updates normalized population spread in free search coordinates."""
        if self._n_free > 0 and population.shape[0] > 1:
            pos_free = self._to_search(population)[:, self.free]
            self.pop_spread = float(
                np.mean(np.std(pos_free, axis=0) / self._free_width)
            )
        else:
            self.pop_spread = 0.0

    def _toroidal_lp(self, unit: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """Unrooted toroidal $L^p$ distance from every row of `unit` to `ref`."""
        gap = np.abs(unit - ref)
        tor = np.minimum(gap, 1.0 - gap)
        if self.p == 1.0:
            return np.sum(tor, axis=1)
        return np.sum(tor**self.p, axis=1)

    def _anchor_budget(self, n: int) -> int:
        """Effective number of anchors for an archive of size `n`."""
        if self.anchors is not None:
            return min(n, self.anchors)
        auto = max(64, min(256, 4 * max(1, self._n_free)))
        return min(n, auto)

    def _sample_anchors(
        self,
        scores: np.ndarray,
        points: np.ndarray | None = None,
        box: np.ndarray | None = None,
    ) -> np.ndarray:
        """Stratified hybrid anchor sampler for high-dimensional ESS."""
        ax = self.archive_x if points is None else points
        sb = self._free_bounds if box is None else box
        width = sb[:, 1] - sb[:, 0]
        n = scores.size
        m = self._anchor_budget(n)
        if n <= m:
            return np.arange(n)

        unit = np.mod((ax - sb[:, 0]) / width, 1.0)
        chosen = np.empty(m, dtype=int)

        # Stage 1: thinned elite anchors for fitness-field estimation.
        m_elite = 1 if self.elite_ratio == 0.0 else min(m - 1, max(1, round(self.elite_ratio * m)))
        chosen[0] = int(np.argmin(scores))
        if m_elite > 1:
            elite_pool_size = min(n, max(m_elite, min(3 * m_elite, max(m_elite, n // 4))))
            elite_pool = np.argpartition(scores, elite_pool_size - 1)[:elite_pool_size]
            elite_unit = unit[elite_pool]
            dist_e = self._toroidal_lp(elite_unit, unit[chosen[0]])
            for i in range(1, m_elite):
                pick_local = int(np.argmax(dist_e))
                chosen[i] = int(elite_pool[pick_local])
                dist_e = np.minimum(dist_e, self._toroidal_lp(elite_unit, unit[chosen[i]]))

        # Stage 2: farthest-point coverage anchors over the rest of the archive.
        if m_elite < m:
            max_pool = max(1024, 8 * m)
            if n > max_pool:
                cand_idx = self.rng.choice(n, size=max_pool, replace=False)
            else:
                cand_idx = np.arange(n)
            cand_unit = unit[cand_idx]
            dist_c = self._toroidal_lp(cand_unit, unit[chosen[0]])
            for j in range(1, m_elite):
                dist_c = np.minimum(dist_c, self._toroidal_lp(cand_unit, unit[chosen[j]]))
            # Mask out any already-chosen elite indices present in cand_idx.
            dist_c[np.isin(cand_idx, chosen[:m_elite])] = -1.0
            for i in range(m_elite, m):
                pick_local = int(np.argmax(dist_c))
                chosen[i] = int(cand_idx[pick_local])
                dist_c[pick_local] = -1.0
                dist_c = np.minimum(dist_c, self._toroidal_lp(cand_unit, unit[chosen[i]]))

        return chosen

    def _effective_fitness_weight(self) -> float:
        """Scales `fitness_weight` down when population spread has collapsed."""
        if not self.adaptive_weight or self.fitness_weight == 0.0:
            return self.fitness_weight
        # Below 5% normalized spread the swarm is trapped in a narrow basin;
        # ramp guidance down so ESS can escape rather than hugging the trap.
        return self.fitness_weight * min(1.0, self.pop_spread / 0.05)

    def _active_box(self, population: np.ndarray) -> np.ndarray:
        """Returns the search-space box (free dims) for ESS placement."""
        use_envelope = self.scope == "envelope" or (
            self.scope == "adaptive" and self.pop_spread >= 0.05
        )
        if not use_envelope:
            return self._free_bounds
        pos_free = self._to_search(population)[:, self.free]
        lo = np.min(pos_free, axis=0)
        hi = np.max(pos_free, axis=0)
        span = np.maximum(hi - lo, 1e-6 * self._free_width)
        pad = self.envelope_pad * span
        box_lo = np.maximum(self._free_bounds[:, 0], lo - pad)
        box_hi = np.minimum(self._free_bounds[:, 1], hi + pad)
        narrow = (box_hi - box_lo) <= 1e-12 * self._free_width
        if np.any(narrow):
            box_lo = np.where(narrow, self._free_bounds[:, 0], box_lo)
            box_hi = np.where(narrow, self._free_bounds[:, 1], box_hi)
        return np.column_stack((box_lo, box_hi))

    def _candidates(
        self, population: np.ndarray, scores: np.ndarray, n_new: int
    ) -> np.ndarray:
        """Asks ESS for `n_new` points away from the archive, guided by its terrain."""
        box = self._active_box(population)
        ax = self.archive_x
        af = self.archive_f
        if box is not self._free_bounds:
            inside = np.all((ax >= box[:, 0]) & (ax <= box[:, 1]), axis=1)
            if int(np.sum(inside)) >= 2:
                ax = ax[inside]
                af = af[inside]
            else:
                ax = self._to_search(population)[:, self.free]
                af = scores

        finite = np.isfinite(af)
        if not finite.any():
            clean = np.zeros_like(af)
            has_fitness = False
        else:
            worst = float(af[finite].max())
            clean = np.where(finite, af, worst)
            has_fitness = True

        keep = self._sample_anchors(clean, points=ax, box=box)
        eff_weight = self._effective_fitness_weight()
        stats: dict = {}
        placed = ess.esa(
            ax[keep],
            box,
            fitness=clean[keep] if has_fitness else None,
            n=n_new,
            p=self.p,
            fitness_weight=eff_weight,
            search_mode=self.search_mode,  # type: ignore[reportArgumentType]
            radius=self.radius,
            radius_target=self.radius_target,
            init_pool=self.k_cand,
            seed=self.rng,
            stats=stats,
        )
        self.last_stats = stats

        # Fixed parameters take the value the population holds.
        positions = np.repeat(self._to_search(population[:1]), n_new, axis=0)
        positions[:, self.free] = placed
        return np.clip(
            self._from_search(positions), self.bounds[:, 0], self.bounds[:, 1]
        )

    def __call__(
        self, epoch: int, fitness: np.ndarray, population: np.ndarray
    ) -> CallbackResult | None:
        """
        Archives the population and, when `trigger` fires, replaces its worst members.

        Returns:
            CallbackResult | None: Structured edit at an event, else ``None``.
        """
        scores = np.asarray(fitness, dtype=float)
        self._archive(population, scores)
        self._update_spread(population)

        if not self.trigger(epoch, scores, population):
            return None
        if self._n_free == 0:
            return None
        n_pop = population.shape[0]
        n_new = min(max(1, round(self.fraction * n_pop)), n_pop - 1)
        if n_new < 1 or self._size < 2:
            return None

        # A failed member (NaN) sorts as the worst, so it is replaced first.
        member = np.where(np.isfinite(scores), scores, np.inf)
        worst = np.argsort(-member, kind="stable")[:n_new]
        edited = population.copy()
        edited[worst] = self._candidates(population, scores, n_new)
        self.events += 1
        self.replaced += n_new
        return CallbackResult(
            population=edited,
            accept=self.accept,
            full_batch=self.full_batch,
        )
