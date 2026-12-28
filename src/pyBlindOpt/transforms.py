"""
Elite-box transform: an invertible map between the elite bounding box and the
unit box.

Points spread evenly over the unit box decode to points that are denser where
the elites are denser. A guided restart uses it to search inside the region of
the best solutions without collapsing onto them.
"""

import typing

import numpy as np

_EPS = 1e-4
_LOG_Q25, _LOG_Q50, _LOG_Q75 = np.log((0.25, 0.50, 0.75)).tolist()


def _rank_weights(k: int) -> np.ndarray:
    """Normalized log-rank weights for `k` elites ordered from best to worst."""
    w = np.log(k + 1.5) - np.log(np.arange(1, k + 1, dtype=float))
    return w / np.sum(w)


def _weighted_quartiles(t: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Column-wise weighted quartiles of the $(k, D)$ array `t`, shape $(3, D)$."""
    order = np.argsort(t, axis=0)
    t_s = np.take_along_axis(t, order, axis=0)
    w_s = w[order]
    cdf = np.cumsum(w_s, axis=0) - 0.5 * w_s
    return np.column_stack(
        [np.interp((0.25, 0.50, 0.75), cdf[:, j], t_s[:, j]) for j in range(t.shape[1])]
    )


def _solve_a(t_l: np.ndarray, t_h: np.ndarray) -> np.ndarray:
    """Bisects `a` in $[0.35, 4]$ so that both outer quartiles share one `b`."""
    ratio = _LOG_Q25 / _LOG_Q75
    a_lo = np.full_like(t_l, 0.35)
    a_hi = np.full_like(t_l, 4.0)
    for _ in range(20):
        a = 0.5 * (a_lo + a_hi)
        too_high = np.log1p(-np.power(t_h, a)) < ratio * np.log1p(-np.power(t_l, a))
        a_hi = np.where(too_high, a, a_hi)
        a_lo = np.where(too_high, a_lo, a)
    return 0.5 * (a_lo + a_hi)


class KumaraswamyTransform:
    """
    One Kumaraswamy CDF per coordinate, fitted to the elites inside their box.

    $$ F(t) = 1 - (1 - t^a)^b $$

    `a` and `b` follow the rank-weighted quartiles of the elites. With few elites
    that fit is unreliable, so it is shrunk in log space towards the
    one-parameter power warp $t^a$ that maps the weighted mean to 0.5: fully at
    an effective elite count of 2, and not at all from `k_full` on.

    Fixed dimensions (equal bounds) keep their value.
    """

    def __init__(self, k_full: float = 14.0) -> None:
        """
        Args:
            k_full (float): Effective number of elites (Kish) from which the
                two-parameter fit is trusted completely; more than 2.
        """
        if k_full <= 2.0:
            raise ValueError(f"k_full must be > 2, got {k_full}")
        self.k_full = float(k_full)

    def fit(self, elites: np.ndarray, bounds: np.ndarray) -> typing.Self:
        """
        Fits the map and returns `self`.

        Args:
            elites (np.ndarray): Best solutions, ordered from best to worst,
                shape $(k, D)$.
            bounds (np.ndarray): Search space bounds, shape $(D, 2)$.
        """
        width = bounds[:, 1] - bounds[:, 0]
        self.free = width > 0.0
        lo, hi = np.min(elites, axis=0), np.max(elites, axis=0)
        # Elites that agree on a coordinate say nothing about its scale.
        flat = (hi - lo) <= 1e-12 * width
        #: Elite bounding box in the search space, shape $(D, 2)$.
        self.box = np.where(flat[:, None], bounds, np.column_stack((lo, hi)))
        #: Region to sample before calling `decode`: the unit box, with zero
        #: width along fixed dimensions.
        self.latent_box = np.column_stack((np.zeros(width.size), self.free.astype(float)))
        self._lo = self.box[:, 0]
        span = np.maximum(self.box[:, 1] - self._lo, 1e-6 * width)
        self._span = np.where(self.free, span, 1.0)

        t = np.clip((elites - self._lo) / self._span, _EPS, 1.0 - _EPS)
        self._fit_unit(t, _rank_weights(elites.shape[0]))
        return self

    def _fit_unit(self, t: np.ndarray, w: np.ndarray) -> None:
        t_l, t_m, t_h = _weighted_quartiles(t, w)
        t_l = np.clip(t_l, 0.01, 0.97)
        t_h = np.clip(t_h, np.minimum(t_l + 0.05, 0.99), 0.99)
        t_l = np.minimum(t_l, t_h - 0.02)
        t_m = np.clip(t_m, t_l + 0.005, t_h - 0.005)
        a = _solve_a(t_l, t_h)
        # `b` by least squares on the log survival at the three quartiles.
        x25, x50, x75 = (np.log1p(-np.power(q, a)) for q in (t_l, t_m, t_h))
        num = x25 * _LOG_Q75 + x50 * _LOG_Q50 + x75 * _LOG_Q25
        b = np.clip(num / np.maximum(x25 * x25 + x50 * x50 + x75 * x75, 1e-12), 0.35, 16.0)

        power = np.clip(_LOG_Q50 / np.log(np.clip(w @ t, 0.15, 0.85)), 0.35, 3.0)
        k_eff = 1.0 / float(np.sum(w * w))
        trust = min(1.0, max(0.0, (k_eff - 2.0) / (self.k_full - 2.0)))
        self.a = np.exp(trust * np.log(a) + (1.0 - trust) * np.log(power))
        self.b = np.exp(trust * np.log(b))

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Maps search-space points to the unit box."""
        t = np.clip((x - self._lo) / self._span, 0.0, 1.0)
        return 1.0 - np.power(1.0 - np.power(t, self.a), self.b)

    def decode(self, u: np.ndarray) -> np.ndarray:
        """Maps points of the unit box to the search space (inverse of `encode`)."""
        u = np.clip(u, 0.0, 1.0)
        t = np.power(1.0 - np.power(1.0 - u, 1.0 / self.b), 1.0 / self.a)
        return np.where(self.free, self._lo + t * self._span, self._lo)
