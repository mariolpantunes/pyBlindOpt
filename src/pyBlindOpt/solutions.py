"""
Shared memory of evaluated solutions.

`SolutionTracker` is an explicit object that the caller creates once and hands to
the initializer, the optimizer and the callbacks as `solutions=`. The first two
fill it, and callbacks read it, so a stagnation callback sees every point that was
paid for, including the ones that selection rejected.
"""

import numpy as np


class SolutionTracker:
    """
    Unique evaluated solutions, good and bad, limited to `max_size`.

    `add` only appends, which keeps it cheap enough for every batch. Duplicates
    are removed and the limit is applied when the content is read, or once
    `2 * max_size` rows are pending, so memory stays bounded.

    Above the limit, the best `elite_ratio * max_size` solutions stay and the
    remaining places go to a uniform random subset of the others. That subset
    follows the density of the visited space, and drawing it is linear in the
    number of rows.
    """

    def __init__(
        self,
        bounds: np.ndarray,
        *,
        max_size: int = 8192,
        elite_ratio: float = 0.5,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """
        Args:
            bounds (np.ndarray): The min/max bounds matrix, shape $(D, 2)$.
            max_size (int): Most solutions kept, at least 2.
            elite_ratio (float): Share of `max_size` reserved for the best
                solutions, in $[0, 1]$. The single best is always kept.
            seed (int | np.random.Generator | None): Source of randomness, used
                only when the limit is exceeded.
        """
        if max_size < 2:
            raise ValueError(f"max_size must be >= 2, got {max_size}")
        if not 0.0 <= elite_ratio <= 1.0:
            raise ValueError(f"elite_ratio must be in [0, 1], got {elite_ratio}")
        shape = np.shape(bounds)
        if len(shape) != 2 or shape[1] != 2:
            raise ValueError(f"bounds must have shape (D, 2), got {shape}")
        self.max_size = int(max_size)
        self.elite_ratio = float(elite_ratio)
        self.rng = np.random.default_rng(seed)
        #: Rows ever added, duplicates and dropped solutions included.
        self.n_evals = 0
        self._dim = shape[0]
        self._x: list[np.ndarray] = []
        self._f: list[np.ndarray] = []
        self._rows = 0
        self._organized = True

    def add(self, positions: np.ndarray, scores: np.ndarray) -> None:
        """
        Appends a batch of evaluated solutions; the arrays are copied.

        Args:
            positions (np.ndarray): Solutions, shape $(N, D)$.
            scores (np.ndarray): Their objective values, shape $(N,)$.
        """
        x = np.array(positions, dtype=float, ndmin=2)
        f = np.array(scores, dtype=float).ravel()
        if x.shape != (f.size, self._dim):
            raise ValueError(f"expected ({f.size}, {self._dim}) positions, got {x.shape}")
        if f.size == 0:
            return
        self._x.append(x)
        self._f.append(f)
        self._rows += f.size
        self.n_evals += f.size
        self._organized = False
        if self._rows >= 2 * self.max_size:
            self._organize()

    def _organize(self) -> None:
        """Drops duplicates (the first score wins), then applies the limit."""
        if self._organized:
            return
        # `+ 0.0` turns -0.0 into 0.0, which has different bytes.
        x, f = np.concatenate(self._x) + 0.0, np.concatenate(self._f)
        keys = x.view(np.dtype((np.void, x.itemsize * self._dim))).ravel()
        _, first = np.unique(keys, return_index=True)
        keep = np.sort(first)  # evaluation order
        if keep.size > self.max_size:
            keep = np.sort(self._thin(keep, f))
        x, f = x[keep], f[keep]
        x.flags.writeable = f.flags.writeable = False  # handed out by the properties
        self._x, self._f, self._rows = [x], [f], f.size
        self._organized = True

    def _thin(self, rows: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """Picks `max_size` of `rows`: the best ones and a random share of the rest."""
        n_elite = max(1, round(self.elite_ratio * self.max_size))
        clean = np.where(np.isnan(scores[rows]), np.inf, scores[rows])
        order = np.argpartition(clean, n_elite - 1)
        rest = self.rng.choice(order[n_elite:], self.max_size - n_elite, replace=False)
        return rows[np.concatenate((order[:n_elite], rest))]

    def __len__(self) -> int:
        self._organize()
        return self._rows

    @property
    def positions(self) -> np.ndarray:
        """Solutions in evaluation order, shape $(len, D)$, read-only."""
        self._organize()
        return self._x[0] if self._x else np.empty((0, self._dim))

    @property
    def scores(self) -> np.ndarray:
        """Objective value of each row of `positions`, read-only."""
        self._organize()
        return self._f[0] if self._f else np.empty(0)
