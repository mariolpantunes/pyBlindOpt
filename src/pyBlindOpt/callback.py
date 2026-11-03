
"""
Optimization Callback Utilities.

Provides ready-to-use callbacks that can be injected into the `Optimizer` loop
to modify behavior (e.g., Early Stopping).
"""


import warnings

import ess  # type: ignore[reportMissingImports]
import numpy as np
import torann  # type: ignore[reportMissingImports]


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
        self.threshold = threshold

    def __call__(
        self, epoch: int, fitness: np.ndarray, population: np.ndarray
    ) -> bool | np.ndarray | None:
        """
        Checks the stop condition.

        Returns:
            bool: True if stop condition is met, False otherwise.
        """
        self.epoch = epoch
        # Safely get the minimum, ignoring NaNs.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            best_fitness = np.nanmin(fitness)

        # If all values are NaN, or the best fitness hits the threshold, stop.
        return bool(np.isnan(best_fitness) or best_fitness < self.threshold)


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
        self.patience = patience
        self.min_delta = min_delta
        self.percentage = percentage
        self.wait = 0
        self.best_score = np.inf
        self.epoch = 0

    def __call__(self, epoch: int, fitness: np.ndarray, population: np.ndarray) -> bool:
        """
        Updates internal counter and checks stop condition.

        Returns:
            bool: True if patience is exhausted.
        """
        self.epoch = epoch
        # Safely get the minimum, ignoring NaNs.
        # Catch warnings if all values are NaN.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            current_best = np.nanmin(fitness)

        # If the entire population failed (all NaNs), treat it as stagnation
        if np.isnan(current_best):
            self.wait += 1
            return self.wait >= self.patience

        # Calculate the required threshold for improvement
        if self.percentage and self.best_score != np.inf:
            # Require an improvement of min_delta * best_score
            # We use abs() in case the objective function yields negative scores
            threshold = self.best_score - (abs(self.best_score) * self.min_delta)
        else:
            threshold = self.best_score - self.min_delta

        # Check for improvement
        if current_best < threshold:
            self.best_score = current_best
            self.wait = 0  # Reset patience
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
    ) -> bool | np.ndarray | None:
        """
        Increments internal epoch counter.
        """
        self.epoch = epoch + 1
        return None


class ClampBounds:
    """
    Population Constraint Callback.

    A population modification callback that forcibly clips all particles to
    stay within the defined search bounds at the end of every epoch.

    **Action:**
    $$ x_{i,d} = \\max(\\min(x_{i,d}, upper_d), lower_d) $$
    """

    def __init__(self, bounds: np.ndarray) -> None:
        """
        Args:
            bounds (np.ndarray): The min/max bounds matrix.
        """
        self.bounds = bounds

    def __call__(
        self, epoch: int, fitness: np.ndarray, population: np.ndarray
    ) -> bool | np.ndarray | None:
        """
        Modifies the population in-place (or returns new array).

        Returns:
            np.ndarray: The clipped population.
        """
        return np.clip(population, self.bounds[:, 0], self.bounds[:, 1])


class EmptySpaceMutation:
    """
    Replaces the worst members by points that ESS places in unexplored space.

    **Every epoch** the callback adds the population it is shown (positions
    and scores) to an archive of everything the run has explored. Repeated
    rows (survivors of selection) are stored once.

    **At a mutation event**, drawn with `probability` per epoch, it asks
    EmptySpaceSearch for $m$ points that keep away from every archived point
    (diversity) and are pulled toward the archived points with good scores
    (the attraction field, built from the scores), and puts them in place of
    the $m$ worst members. The best members are never touched.

    The callback does not evaluate anything: the optimizer evaluates every
    member a callback changed, which costs $m$ objective calls per event.
    A candidate may score worse than the member it replaced; what it brings
    is a member in a region the run has not explored, chosen near good ones.

    **Action:** with $A$ the archive and $W$ the $m$ worst members,
    $$ W \\leftarrow \\mathrm{esa}(A, n=m, \\mathrm{attractiveness}=-f(A)) $$
    """

    def __init__(
        self,
        bounds: np.ndarray,
        probability: float = 0.1,
        fraction: float = 0.2,
        warmup: int = 1,
        attraction_weight: float = 0.5,
        log_dims: np.ndarray | None = None,
        anchors: int | None = 128,
        p: float = 1.0,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """
        Args:
            bounds (np.ndarray): The min/max bounds matrix, shape $(d, 2)$.
            probability (float): Chance of a mutation event per epoch, in
                $(0, 1]$.
            fraction (float): Share of the population replaced per event, in
                $(0, 1)$; at least one member, never the best.
            warmup (int): Epochs before the first event; the archive needs
                a few generations to describe the landscape.
            attraction_weight (float): ESS pull toward good archived points;
                0 places the candidates by repulsion alone.
            log_dims (np.ndarray | None): Boolean mask of the dimensions to
                place in log space, for positive parameters whose box spans
                decades: linear distances would ignore all but the top decade.
            anchors (int | None): Archived points handed to ESS per event,
                chosen by farthest-point sampling from the best one; `None`
                hands over the whole archive. The archive itself keeps every
                point.
            p (float): Exponent of the toroidal $L_p$ distance, used both by
                the sampling and by the torann index handed to ESS (ESS's
                default index is $L_1$); $p < 1$ suits high dimension.
            seed (int | np.random.Generator | None): Source of randomness.

        Raises:
            ValueError: If an argument is outside its range or a `log_dims`
                dimension is not strictly positive.
        """
        if not 0.0 < probability <= 1.0:
            raise ValueError(f"probability must be in (0, 1], got {probability}")
        if not 0.0 < fraction < 1.0:
            raise ValueError(f"fraction must be in (0, 1), got {fraction}")
        if warmup < 0:
            raise ValueError(f"warmup must be at least 0, got {warmup}")
        if anchors is not None and anchors < 2:
            raise ValueError(f"anchors must be at least 2, got {anchors}")
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}")
        self.bounds = np.array(bounds, dtype=float)
        self.probability = probability
        self.fraction = fraction
        self.warmup = warmup
        self.attraction_weight = attraction_weight
        n_dim = self.bounds.shape[0]
        mask = np.zeros(n_dim, dtype=bool) if log_dims is None else np.asarray(log_dims, dtype=bool)
        if np.any(self.bounds[mask, 0] <= 0):
            raise ValueError("log_dims needs strictly positive bounds")
        self.log_dims = mask
        self.anchors = anchors
        self.p = float(p)
        self.rng = np.random.default_rng(seed)
        # ESS divides by the box width, so a fixed parameter stays out of it.
        self.free = self.bounds[:, 1] > self.bounds[:, 0]
        self.search_bounds = self._to_search(self.bounds.T).T
        self.archive_x = np.empty((0, int(self.free.sum())))
        self.archive_f = np.empty(0)
        self._seen: set[bytes] = set()
        self.events = 0
        self.replaced = 0

    def _to_search(self, x: np.ndarray) -> np.ndarray:
        """Maps positions to the space ESS works in."""
        out = np.array(x, dtype=float)
        out[..., self.log_dims] = np.log(out[..., self.log_dims])
        return out

    def _from_search(self, x: np.ndarray) -> np.ndarray:
        """Maps positions back from the space ESS works in."""
        out = np.array(x, dtype=float)
        out[..., self.log_dims] = np.exp(out[..., self.log_dims])
        return out

    def _archive(self, population: np.ndarray, scores: np.ndarray) -> None:
        """Adds the rows not seen before to the archive."""
        rows = [i for i in range(population.shape[0]) if population[i].tobytes() not in self._seen]
        if not rows:
            return
        self._seen.update(population[i].tobytes() for i in rows)
        positions = self._to_search(population[rows])[:, self.free]
        self.archive_x = np.vstack([self.archive_x, positions])
        self.archive_f = np.concatenate([self.archive_f, scores[rows]])

    def _index(self) -> "torann.ToroidalNN":
        """The torann index ESS runs on, with this callback's $L_p$.

        `p` reaches torann only when it differs from 1, ESS's own default,
        because released torann (0.5.1) has no `p`; $p < 1$ needs torann >= 0.5.2.
        """
        seed = int(self.rng.integers(2**31))
        if self.p == 1.0:
            return torann.ToroidalNN(seed=seed)
        return torann.ToroidalNN(seed=seed, p=self.p)

    def _sample_anchors(self, scores: np.ndarray) -> np.ndarray:
        """Farthest-point sampling of the archive, from its best point.

        A converged run holds most of its archive in one tight cluster; handed
        over whole, that cluster makes all other space look empty and pushes
        ESS to the edge of the box. Max-min sampling keeps the spread of the
        explored region and thins the cluster. Distances are the toroidal
        $L_p$ of ESS and torann on the unit torus (the box mapped to
        $[0, 1)^d$), at $O(m n d)$ cost. The sum $\\sum_i g_i^p$ of the axis
        gaps orders points as the $L_p$ distance does, so the root is skipped.
        """
        n = scores.size
        if self.anchors is None or n <= self.anchors:
            return np.arange(n)
        sb = self.search_bounds[self.free]
        unit = np.mod((self.archive_x - sb[:, 0]) / (sb[:, 1] - sb[:, 0]), 1.0)

        def lp(i: int) -> np.ndarray:
            gap = np.abs(unit - unit[i])
            return np.sum(np.minimum(gap, 1.0 - gap) ** self.p, axis=1)

        chosen = np.empty(self.anchors, dtype=int)
        chosen[0] = int(np.argmin(scores))
        dist = lp(chosen[0])
        for i in range(1, self.anchors):
            chosen[i] = int(np.argmax(dist))
            dist = np.minimum(dist, lp(chosen[i]))
        return chosen

    def _candidates(self, population: np.ndarray, n_new: int) -> np.ndarray:
        """Asks ESS for `n_new` points away from the archive, pulled to its good points."""
        finite = np.isfinite(self.archive_f)
        worst = self.archive_f[finite].max() if finite.any() else 0.0
        # A failed evaluation takes the worst finite score: ranks, not values, reach ESS.
        clean = np.where(finite, self.archive_f, worst)
        keep = self._sample_anchors(clean)
        placed = ess.esa(
            self.archive_x[keep],
            self.search_bounds[self.free],
            n=n_new,
            index=self._index(),
            seed=self.rng,
            attractiveness=-clean[keep],
            attraction_weight=self.attraction_weight,
            att_model="idw",
            attraction_metric="cauchy",
            attraction_kwargs={"power": 1.0},
        )
        # Fixed parameters take the value the population holds.
        positions = np.repeat(self._to_search(population[:1]), n_new, axis=0)
        positions[:, self.free] = placed
        return np.clip(self._from_search(positions), self.bounds[:, 0], self.bounds[:, 1])

    def __call__(self, epoch: int, fitness: np.ndarray, population: np.ndarray) -> np.ndarray | None:
        """
        Archives the population and, at an event, replaces its worst members.

        Returns:
            np.ndarray | None: The edited population at an event, else `None`.
            The optimizer evaluates the replaced members.
        """
        scores = np.asarray(fitness, dtype=float)
        self._archive(population, scores)
        if epoch < self.warmup or self.rng.random() >= self.probability:
            return None
        n_pop = population.shape[0]
        n_new = min(max(1, round(self.fraction * n_pop)), n_pop - 1)
        if n_new < 1 or self.archive_f.size < 2:
            return None
        # A failed member (NaN) sorts as the worst, so it is replaced first.
        member = np.where(np.isfinite(scores), scores, np.inf)
        worst = np.argsort(-member, kind="stable")[:n_new]
        edited = population.copy()
        edited[worst] = self._candidates(population, n_new)
        self.events += 1
        self.replaced += n_new
        return edited
