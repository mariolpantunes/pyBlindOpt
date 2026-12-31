
"""
Population initialization strategies.

Includes advanced sampling and initialization techniques beyond simple randomness,
such as Opposition-Based Learning (OBL) and ESA-based strategies to improve
initial convergence.
"""


import collections.abc
import logging

import ess  # type: ignore[reportMissingImports]
import numpy as np

import pyBlindOpt.utils as utils
from pyBlindOpt.solutions import SolutionTracker
from pyBlindOpt.transforms import Transform

logger = logging.getLogger(__name__)


def get_initial_population(
    n_pop: int, bounds: np.ndarray, sampler: utils.Sampler
) -> np.ndarray:
    """
    Generates a population matrix using a specified Sampler.

    Args:
        n_pop (int): Number of individuals.
        bounds (np.ndarray): Search space bounds.
        sampler (utils.Sampler): The sampling strategy (Random, LHS, Sobol, etc.).

    Returns:
        np.ndarray: Population matrix $(N, D)$.
    """
    return sampler.sample(n_pop, bounds)


def _parse_population_arg(
    population: np.ndarray | utils.Sampler | None,
    n_pop: int,
    bounds: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """
    Standardizes the population argument handling.

    Converts user input (None, Array, or Sampler) into a concrete population array.
    """
    if not isinstance(population, np.ndarray) and n_pop < 1:
        # Only a drawn population is sized by `n_pop`; a supplied array
        # overrides it below, so it is not this function's business then.
        raise ValueError(f"n_pop must be >= 1, got {n_pop}")

    if isinstance(population, utils.Sampler):
        pop = get_initial_population(n_pop, bounds, population)
    elif isinstance(population, np.ndarray):
        pop = utils.check_bounds(population, bounds)
        n_pop = pop.shape[0]  # Update n_pop to match provided array
    elif population is None:
        sampler = utils.RandomSampler(rng)
        pop = get_initial_population(n_pop, bounds, sampler)
    else:
        raise ValueError("Population must be None, ndarray, or PopulationSampler.")

    return pop, n_pop


_OPP_ACTIVE_MODES = ("standard", "quasi", "quasi_reflected", "centroid", "generalized")
_OPP_MODES = ("none", *_OPP_ACTIVE_MODES)


def _score(
    points: np.ndarray,
    objective: collections.abc.Callable,
    n_pop: int,
    n_jobs: int,
    solutions: SolutionTracker | None,
) -> np.ndarray:
    """Evaluates `points` in batches of `n_pop` rows and records them in `solutions`."""
    if points.shape[0] == 0:
        return np.empty(0)
    scores = np.concatenate([
        utils.compute_objective(points[i : i + n_pop], objective, n_jobs)
        for i in range(0, points.shape[0], n_pop)
    ])
    if solutions is not None:
        solutions.add(points, scores)
    return scores


def _oppose(
    pop: np.ndarray,
    bounds: np.ndarray,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply an opposition transform to `pop` within `bounds`.

    Supported modes: ``'standard'``, ``'quasi'`` (QOBL), ``'quasi_reflected'``
    (QROBL), ``'centroid'`` (COBL), and ``'generalized'`` (GOBL).
    """
    lower, upper = bounds[:, 0], bounds[:, 1]
    if mode == "standard":
        opp = lower + (upper - pop)
    elif mode == "quasi":
        opp = lower + (upper - pop)
        center = lower + (upper - lower) / 2.0
        opp = rng.uniform(np.minimum(center, opp), np.maximum(center, opp))
    elif mode == "quasi_reflected":
        center = lower + (upper - lower) / 2.0
        opp = rng.uniform(np.minimum(center, pop), np.maximum(center, pop))
    elif mode == "centroid":
        centroid = np.mean(pop, axis=0)
        opp = 2.0 * centroid - pop
        oob = (opp < lower) | (opp > upper)
        if np.any(oob):
            opp = np.where(oob, rng.uniform(lower, upper, size=opp.shape), opp)
    elif mode == "generalized":
        dyn_lo = np.min(pop, axis=0)
        dyn_hi = np.max(pop, axis=0)
        k = rng.uniform(0.0, 1.0, size=(pop.shape[0], 1))
        opp = k * (dyn_lo + dyn_hi) - pop
        oob = (opp < dyn_lo) | (opp > dyn_hi)
        if np.any(oob):
            opp = np.where(oob, rng.uniform(dyn_lo, dyn_hi, size=opp.shape), opp)
    else:
        raise ValueError(f"Unknown opposition mode {mode!r}")
    return utils.check_bounds(opp, bounds)


def _obl_init(
    objective: collections.abc.Callable,
    bounds: np.ndarray,
    population: np.ndarray | utils.Sampler | None,
    n_pop: int,
    n_jobs: int,
    seed: int | np.random.Generator | None,
    *,
    mode: str,
    n_rounds: int = 1,
    solutions: SolutionTracker | None = None,
) -> np.ndarray:
    """Shared OBL initializer pipeline with strict `n_pop`-row batching."""
    if n_rounds < 1:
        raise ValueError(f"n_rounds must be >= 1, got {n_rounds}")
    if n_rounds > 1 and isinstance(population, np.ndarray):
        raise ValueError("n_rounds > 1 cannot be combined with a fixed population array.")

    rng = (
        np.random.default_rng(seed)
        if not isinstance(seed, np.random.Generator)
        else seed
    )

    if n_rounds == 1:
        pop, n_pop = _parse_population_arg(population, n_pop, bounds, rng)
    else:
        if n_pop < 1:
            raise ValueError(f"n_pop must be >= 1, got {n_pop}")
        if isinstance(population, utils.Sampler):
            sampler = population
        elif population is None:
            sampler = utils.RandomSampler(rng)
        else:
            raise ValueError("Population must be None, ndarray, or PopulationSampler.")
        pop = get_initial_population(n_rounds * n_pop, bounds, sampler)

    pop_opp = _oppose(pop, bounds, mode, rng)
    scores = _score(pop, objective, n_pop, n_jobs, solutions)
    scores_opp = _score(pop_opp, objective, n_pop, n_jobs, solutions)

    combined_pop = np.vstack((pop, pop_opp))
    combined_scores = np.concatenate((scores, scores_opp))
    idx = utils.select_indices(
        combined_pop, combined_scores, n_pop, selection="best", diversity_weight=0.0, rng=rng
    )
    return combined_pop[idx]


def opposition_based(
    objective: collections.abc.Callable,
    bounds: np.ndarray,
    population: np.ndarray | utils.Sampler | None = None,
    n_pop: int = 10,
    n_jobs: int = 1,
    seed: int | np.random.Generator | None = 42,
    *,
    n_rounds: int = 1,
    solutions: SolutionTracker | None = None,
) -> np.ndarray:
    """
    Opposition-Based Learning (OBL) Initialization.

    Generates a population (of size ``n_rounds * n_pop``) and its opposite
    ($\\breve{x} = a + b - x$), evaluates strictly in ``n_pop``-row batches,
    and selects the fittest ``n_pop`` individuals from the ``2 * n_rounds * n_pop`` pool.
    """
    return _obl_init(
        objective, bounds, population, n_pop, n_jobs, seed, mode="standard", n_rounds=n_rounds, solutions=solutions
    )


def round_init(
    objective: collections.abc.Callable,
    bounds: np.ndarray,
    sampler: utils.Sampler,
    n_pop: int = 10,
    n_rounds: int = 3,
    diversity_weight: float = 0.5,
    n_jobs: int = 1,
    *,
    solutions: SolutionTracker | None = None,
) -> np.ndarray:
    """
    Tournament-like Initialization.

    Samples a larger pool ($N \\times \\text{rounds}$), evaluates them, and selects
    the final $N$ based on a weighted combination of Fitness and Diversity (Crowding Distance).

    **Selection Probability:**
    $$ P(x) \\propto (1 - w) \\cdot P_{fitness}(x) + w \\cdot P_{diversity}(x) $$

    Args:
        n_rounds (int): Multiplier for pool size.
        diversity_weight (float): Trade-off between quality (0.0) and spread (1.0).

    Returns:
        np.ndarray: Selected population.
    """
    total_candidates = n_pop * n_rounds
    full_pool = sampler.sample(total_candidates, bounds)

    fitness = _score(full_pool, objective, n_pop, n_jobs, solutions)

    prob_fitness = utils.score_2_probs(fitness)

    if diversity_weight > 0:
        crowding = utils.compute_crowding_distance(full_pool)
        prob_dist = utils.score_2_probs(-crowding)
    else:
        prob_dist = np.zeros_like(prob_fitness)

    final_probs = (1.0 - diversity_weight) * prob_fitness + diversity_weight * prob_dist
    # Normalize (Floating point math might make sum slightly != 1.0)
    final_probs /= np.sum(final_probs)

    selected_indices = sampler.rng.choice(
        total_candidates, size=n_pop, replace=False, p=final_probs
    )

    return full_pool[selected_indices]


def quasi_opposition_based(
    objective: collections.abc.Callable,
    bounds: np.ndarray,
    population: np.ndarray | utils.Sampler | None = None,
    n_pop: int = 10,
    n_jobs: int = 1,
    seed: int | np.random.Generator | None = 42,
    *,
    n_rounds: int = 1,
    solutions: SolutionTracker | None = None,
) -> np.ndarray:
    """
    Quasi-Opposition Based Learning (QOBL) Initialization.

    Samples each opposite point uniformly between the domain center $C$ and
    the standard opposite $\\breve{x}$, evaluates in ``n_pop``-row batches, and
    returns the fittest ``n_pop`` individuals from the ``2 * n_rounds * n_pop`` pool.
    """
    return _obl_init(
        objective, bounds, population, n_pop, n_jobs, seed, mode="quasi", n_rounds=n_rounds, solutions=solutions
    )


def quasi_reflected_opposition_based(
    objective: collections.abc.Callable,
    bounds: np.ndarray,
    population: np.ndarray | utils.Sampler | None = None,
    n_pop: int = 10,
    n_jobs: int = 1,
    seed: int | np.random.Generator | None = 42,
    *,
    n_rounds: int = 1,
    solutions: SolutionTracker | None = None,
) -> np.ndarray:
    """
    Quasi-Reflected Opposition-Based Learning (QROBL) Initialization.

    Samples each quasi-reflected point uniformly between the base point $x$
    and the domain center $C = (a + b) / 2$ (Ergezer et al., 2009), evaluates in
    ``n_pop``-row batches, and returns the fittest ``n_pop`` individuals.
    """
    return _obl_init(
        objective, bounds, population, n_pop, n_jobs, seed,
        mode="quasi_reflected", n_rounds=n_rounds, solutions=solutions,
    )


def generalized_opposition_based(
    objective: collections.abc.Callable,
    bounds: np.ndarray,
    population: np.ndarray | utils.Sampler | None = None,
    n_pop: int = 10,
    n_jobs: int = 1,
    seed: int | np.random.Generator | None = 42,
    *,
    n_rounds: int = 1,
    solutions: SolutionTracker | None = None,
) -> np.ndarray:
    """
    Generalized / Stochastic Opposition-Based Learning (GOBL) Initialization.

    Uses dynamic per-dimension bounds $[a_j, b_j] = [\\min_i x_{ij}, \\max_i x_{ij}]$
    and per-individual scaling $k_i \\sim U(0, 1)$ in $\\breve{x}_{ij} = k_i(a_j + b_j) - x_{ij}$
    with uniform repair into $[a_j, b_j]$ (Wang et al., 2011).
    """
    return _obl_init(
        objective, bounds, population, n_pop, n_jobs, seed,
        mode="generalized", n_rounds=n_rounds, solutions=solutions,
    )


def centroid_opposition_based(
    objective: collections.abc.Callable,
    bounds: np.ndarray,
    population: np.ndarray | utils.Sampler | None = None,
    n_pop: int = 10,
    n_jobs: int = 1,
    seed: int | np.random.Generator | None = 42,
    *,
    n_rounds: int = 1,
    solutions: SolutionTracker | None = None,
) -> np.ndarray:
    """
    Centroid Opposition-Based Learning (COBL) Initialization.

    Reflects each individual across the population centroid $M = \\mathrm{mean}(P_0)$
    via $\\breve{x}_i = 2 M - x_i$ with uniform in-bounds repair (Rahnamayan et al., 2014).
    """
    return _obl_init(
        objective, bounds, population, n_pop, n_jobs, seed,
        mode="centroid", n_rounds=n_rounds, solutions=solutions,
    )


#: The empty-space backend behind the `force` knob of :func:`oblesa`.
def _ess_engine(
    samples: np.ndarray,
    bounds: np.ndarray,
    *,
    n: int,
    seed=None,
    scores: np.ndarray | None = None,
    fitness_weight: float = 1.0,
    p: float = 1.0,
    search_mode: str = "auto",
    radius: float | None = None,
    radius_target: int | None = None,
    k_cand: int = 64,
    anchors: int | None = None,
    elite_ratio: float = 0.5,
    **ignored,
) -> np.ndarray:
    """The EmptySpaceSearch relaxation, behind this module's engine contract.

    `ess.esa` places the points on the torus and relaxes them under repulsion.
    With `scores` it also treats the measured pool as a terrain: ESS builds one
    inverse-distance estimate (neighbourhood size and trust chosen by
    leave-one-out), damps the uphill part of each step and weighs it in the
    placement. This adapts it rather than changing it, because the `accepts`
    capability protocol is pyBlindOpt's convention and ESS should not have to
    know about it.

    Polarity is the same on both sides: ESS's `fitness` is *lower is better*
    and OBLESA minimises, so the scores go over unchanged. A non-finite score
    (a penalised or failed evaluation) is passed as the worst finite one,
    because ESS refuses it.

    Args:
        samples (np.ndarray): Points already occupying the space, shape (M, D).
        bounds (np.ndarray): Search space bounds, shape (D, 2).
        n (int): How many points to place.
        seed: Random seed or Generator.
        scores (np.ndarray | None): Objective values for `samples`, lower
            better. Without them this is pure repulsion.
        fitness_weight (float): Weight of the terrain, non-negative. Zero is
            pure repulsion.
        p (float): Exponent of the toroidal L^p metric, at most 1.
        search_mode (str): ``'auto'``, ``'k_nn'`` or ``'radius'``.
        radius (float | None): Interaction radius as a fraction of the torus
            diameter, in (0, 1]. None or 0 derives it.
        radius_target (int | None): Neighbours a derived radius should hold.
        k_cand (int): Candidates per placement, forwarded as `init_pool`.
        **ignored: Accepted and dropped, for signature compatibility.

    Returns:
        np.ndarray: The `n` placed points, shape (n, D).

    """
    del ignored
    b = np.asarray(bounds, dtype=float)
    dim = b.shape[0]
    if n <= 0:
        return np.empty((0, dim), dtype=float)

    lo, hi = b[:, 0], b[:, 1]
    free = (hi - lo) > 0.0
    if not np.any(free):
        return np.tile(lo, (n, 1))

    fitness = None
    if scores is not None:
        fitness = np.asarray(scores, dtype=float).ravel()
        finite = np.isfinite(fitness)
        if not finite.any():
            fitness = None
        elif not finite.all():
            fitness = np.where(finite, fitness, fitness[finite].max())

    if anchors is not None and samples.shape[0] > anchors:
        score_arr = np.zeros(samples.shape[0], dtype=float) if fitness is None else fitness
        keep = utils.select_anchors(
            samples,
            score_arr,
            b,
            max_anchors=anchors,
            elite_ratio=elite_ratio,
            p=p,
            rng=seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed),
        )
        samples = samples[keep]
        if fitness is not None:
            fitness = fitness[keep]

    placed = ess.esa(
        samples[:, free],
        b[free],
        n=n,
        seed=seed,
        fitness=fitness,
        fitness_weight=fitness_weight,
        p=p,
        search_mode=search_mode,  # type: ignore[reportArgumentType]
        radius=radius,
        radius_target=radius_target,
        init_pool=k_cand,
    )
    out = np.tile(lo, (n, 1))
    out[:, free] = placed
    return utils.check_bounds(out, b)


_ess_engine.accepts = frozenset(  # type: ignore[reportFunctionMemberAccess]
    {"scores", "k_cand", "fitness_weight", "p", "search_mode", "radius",
     "radius_target", "anchors", "elite_ratio"})


def uniform_engine(
    samples: np.ndarray,
    bounds: np.ndarray,
    *,
    n: int,
    seed=None,
    **ignored,
) -> np.ndarray:
    """OBLESA's pipeline with the empty-space stage replaced by uniform draws.

    A diagnostic, not an alternative. Swapping it in holds the pool's *shape*
    fixed -- same rounds, same opposition, same anchor set, same selection --
    and varies only where the probe block lands, which is the one substitution
    that separates what the pipeline contributes from what the placement does.
    `random4x` and its relatives match the pool's *size* and cannot do this:
    they replace the whole pipeline, so a difference against them could come
    from anywhere in it.

    It declares no capabilities, so the dispatch in `oblesa` hands it nothing
    and the draws stay unguided by fitness. That is deliberate: a null that
    quietly read `scores` would be a cheap surrogate search rather than a null.

    Args:
        samples (np.ndarray): The anchors, ignored -- that is the point.
        bounds (np.ndarray): Search space bounds, shape (D, 2).
        n (int): How many points to draw.
        seed: Random seed or Generator.
        **ignored: Accepted and dropped, for signature compatibility.

    Returns:
        np.ndarray: `n` uniform points, shape (n, D).
    """
    del samples, ignored
    rng = np.random.default_rng(seed)
    lo, hi = bounds[:, 0], bounds[:, 1]
    return rng.uniform(lo, hi, size=(n, bounds.shape[0]))


#: Empty, so `oblesa` forwards it nothing at all. See `uniform_engine`.
uniform_engine.accepts = frozenset()  # type: ignore[reportFunctionMemberAccess]


_ESS_SCOPES = ("dual", "local", "global")


def _local_box(
    population: np.ndarray,
    scores: np.ndarray,
    bounds: np.ndarray,
    n_elites: int,
    pad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a padded bounding box around the top-`n_elites` members and return `(box, inside_idx)`."""
    if population.shape[0] < 2:
        return bounds, np.arange(population.shape[0])
    k = max(2, min(population.shape[0], n_elites))
    el_idx = np.argsort(scores, kind="stable")[:k]
    elites = population[el_idx]
    lo = np.min(elites, axis=0)
    hi = np.max(elites, axis=0)
    width = bounds[:, 1] - bounds[:, 0]
    free = width > 0.0
    span = np.maximum(hi - lo, 1e-6 * width)
    b_lo = np.where(free, np.maximum(bounds[:, 0], lo - pad * span), bounds[:, 0])
    b_hi = np.where(free, np.minimum(bounds[:, 1], hi + pad * span), bounds[:, 1])
    narrow = free & ((b_hi - b_lo) <= 1e-12 * width)
    b_lo = np.where(narrow, bounds[:, 0], b_lo)
    b_hi = np.where(narrow, bounds[:, 1], b_hi)
    box = np.column_stack((b_lo, b_hi))
    inside = np.all((population >= box[:, 0]) & (population <= box[:, 1]), axis=1)
    idx = np.flatnonzero(inside) if int(np.sum(inside)) >= 2 else el_idx
    return box, idx


def _probe_region(
    transform: Transform,
    points: np.ndarray,
    scores: np.ndarray,
    elites: np.ndarray,
    bounds: np.ndarray,
    place: collections.abc.Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    """
    Places new points in the elite region, through `transform`.

    Args:
        transform (Transform): Refitted here.
        points (np.ndarray): Evaluated solutions, shape (M, D).
        scores (np.ndarray): Their objective values.
        elites (np.ndarray): Indices of the elites, from best to worst.
        bounds (np.ndarray): Search space bounds, shape (D, 2).
        place (Callable): `(points, scores, box)` to new points in that box.

    Returns:
        np.ndarray: The new points in the search space, inside `bounds`.
    """
    transform.fit(points[elites], bounds)
    inside = np.flatnonzero(transform.contains(points))
    if inside.size < 2:
        inside = elites
    box = transform.latent_box
    # Rounding can put an elite that defines the latent box just outside it.
    anchors = utils.check_bounds(transform.encode(points[inside]), box)
    return utils.check_bounds(transform.decode(place(anchors, scores[inside], box)), bounds)


def oblesa_pool_size(
    n_pop: int,
    *,
    n_ess: int | None = None,
    rounds: int = 1,
    opp: str = "quasi",
    scope: str = "dual",
) -> int:
    """
    How many points `oblesa` will evaluate, from the knobs alone.

    The pool size is fully determined before anything runs, so it is a
    function of the arguments rather than something a caller has to discover
    by executing a search and reading a value back out. Budget accounting
    needs it up front -- an experiment sizing a run against a fixed evaluation
    budget cannot afford to spend the budget to learn what it cost.

    Args:
        n_pop (int): Population size, and the size of every objective call.
        n_ess (int | None): Empty-space block per ESS stage. Defaults to `n_pop`;
            zero disables the stage.
        rounds (int): How many times the empty-space stage runs. Under
            `scope='dual'`, each round runs one local stage followed by one
            global stage (`2 * n_ess` evaluations per round).
        opp (str): 'none', 'standard', 'quasi', 'quasi_reflected', 'centroid',
            or 'generalized'.
        scope (str): Empty-space scope mode: `'dual'` (local elite-box then
            global-bounds per round), `'local'`, or `'global'`.

    Returns:
        int: Total points evaluated, which is also the pool `selection` picks
        `n_pop` rows from.
    """
    if scope not in _ESS_SCOPES:
        raise ValueError(f"scope must be one of {_ESS_SCOPES}, got {scope!r}")
    block = n_pop if opp == "none" else 2 * n_pop
    n_ess = n_pop if n_ess is None else int(n_ess)
    if n_ess <= 0:
        return block
    steps_per_round = 2 if scope == "dual" else 1
    return block + rounds * steps_per_round * n_ess


def oblesa(
    objective: collections.abc.Callable,
    bounds: np.ndarray,
    *,
    population: np.ndarray | utils.Sampler | None = None,
    n_pop: int = 30,
    selection: str = "best",
    opp: str = "quasi",
    force_weight: float = 1.0,
    seed: int | np.random.Generator | None = None,
    n_jobs: int = 1,
    n_ess: int | None = None,
    rounds: int = 1,
    k_cand: int = 64,
    p: float = 1.0,
    search_mode: str = "auto",
    radius: float | None = None,
    radius_target: int | None = None,
    anchors: int | None = None,
    elite_ratio: float = 0.5,
    engine: collections.abc.Callable | None = None,
    diversity_weight: float = 0.25,
    scope: str = "dual",
    local_fraction: float = 0.25,
    envelope_pad: float = 0.0,
    transform: Transform | None = None,
    solutions: SolutionTracker | None = None,
) -> np.ndarray:
    """
    OBLESA (Opposition-Based Learning with Empty Space Search) Initialization.

    Combines OBL with Empty Space Search (`ess.esa`) to ensure
    the population is not only high-quality but also maximally distributed
    (low potential energy configuration).

    The pipeline is four stages, each with its own knob::

        P_0    <- sample                        n_pop points
        P_obl  <- oppose(P_0)         `opp`     n_pop points
        A      <- P_0 u P_obl                            (the anchors)
        repeat `rounds` times:
            P_ess  <- probe empty space in A   `engine`  n_ess points
            A      <- A u P_ess                          (now measured)
        return select(A)                       `selection`

    so the candidate pool is `2 * n_pop + 2 * rounds * n_ess` under
    `scope='dual'` (`4N` by default for `rounds=1`: `2N` base+opposition, `1N`
    local elite-box ESS, and `1N` global ESS), `2 * n_pop + rounds * n_ess`
    under `scope='global'` or `scope='local'` (`3N` for `rounds=1`), or `2N`
    for plain OBL (`n_ess=0`).

    **How much of the empty-space block survives is a selection question,
    not a reserved-slot one.** The empty-space candidates are probes: one that
    is discarded found an unpromising region cheaply, which is the mechanism
    working, and one that is kept found something. How aggressively the pool
    is filtered is controlled by `selection` -- `'best'` for greedy, `'prob'`
    for roulette, `'maximin'` for spread over the fittest -- together with
    `diversity_weight`. Those cover the range without forcing any block into
    the population regardless of what it found.

    Args:
        objective (Callable): The objective function to minimize.
        bounds (np.ndarray): Search space boundaries of shape (D, 2).
        population (ndarray | Sampler | None): Initial population or Sampler.
            If None, RandomSampler is used.
        n_pop (int): Number of individuals to select for the final population,
            and the size of every objective call this function makes.
        selection (str): Selection strategy: 'best' (greedy), 'prob' (roulette
            over the blended score -- *not* uniform sampling -- that always
            keeps the best point) or 'maximin'
            (sequential maximin over the fittest candidates). See
            :func:`pyBlindOpt.utils.select_indices`.
        opp (str): Opposition applied to the base sample: ``'none'``, ``'standard'``,
            ``'quasi'`` (QOBL), ``'quasi_reflected'`` (QROBL), ``'centroid'`` (COBL),
            or ``'generalized'`` (GOBL). ``'none'`` makes this random + empty-space
            with no opposition stage at all.
        force_weight (float): How strongly the measured fitness shapes the
            probes, as ESS's `fitness_weight`: uphill motion on the fitness
            terrain is damped and the placement weighs it. Non-negative. Zero
            reduces the placement to pure novelty, which makes a sweep over
            this an ablation rather than a comparison of two methods.
        seed (int | Generator | None): Random seed or Generator instance.
        n_jobs (int): Number of parallel jobs for objective evaluation.
        transform (Transform | None): Any `transforms.Transform`, such as
            `KumaraswamyTransform()`. It is refitted to the elites of every
            local stage, and the probes are placed in its latent box, so they
            follow the elites.
            ``None`` places them evenly in the elite box. Needs a `scope` with a
            local stage and ``envelope_pad=0``.
        solutions (SolutionTracker | None): Receives every evaluated point, the
            ones that selection discards included.
        n_ess (int | None): Size of the empty-space block. Defaults to `n_pop`.
            Zero disables the stage, reducing this to OBL under `selection`.

            Must be a whole number of populations -- `n_ess` has to divide by
            `n_pop`. Every objective call this function makes is exactly
            `n_pop` rows, and a block that does not divide evenly leaves a
            short final call, which breaks callers whose objective is sized
            for a fixed batch. Rejected up front rather than left to surface
            as an odd-shaped call.
        rounds (int): How many times the empty-space stage runs, each round
            probing against everything the previous rounds placed **and
            measured**. `rounds=1` is the single-pass pipeline.

            **The default is 1, which is OBLESA as published.** Additional
            rounds exist so a caller can take better advantage of the
            attraction model, and that is a decision for them: each one costs
            a further `n_ess` objective evaluations, and a default that spends
            three times the budget is not a default, it is a policy imposed on
            everyone who did not read this paragraph.

            Two sweeps do measure 3 as the strongest setting at every
            dimension on every optimizer that responds to initialization at
            all -- it was the largest single effect found -- so a caller with
            budget to spend should raise it. That is a recommendation, and it
            reads better as one than as a number nobody chose.

            This is not the same purchase as a larger `n_ess`, though it costs
            the same evaluations: `n_ess=2*n_pop, rounds=1` places 2N probes
            against 2N anchors in one shot, while `n_ess=n_pop, rounds=2`
            places N, *evaluates them*, and places the second N against 3N
            anchors that now include N points in the regions the first round
            chose.

            That difference is the whole point, and it is a high-dimensional
            one. The attraction field is fitted once per round from the
            anchors (see `force_weight`); with only 2N anchors it is
            extrapolating everywhere the probes actually go, and above roughly
            d=32 there are not enough of them to pin a field down at all.
            A round converts the previous round's guesses into measurements
            sited exactly where the field was least sure, which is the cheapest
            available way to buy back identifiability.

            Rounds keep the `n_pop` evaluation-group contract intact: each one
            adds whole `n_pop`-sized calls, never a wider batch.

            The cost is serial. `rounds` rounds mean `rounds` separate
            relaxations and `rounds` field fits, which cannot overlap, so wall
            clock grows with it even where the evaluation count does not.

        k_cand (int): Candidates the probe search draws per placed point,
            reaching `ess.esa` as `init_pool`. Accuracy knob of the placement;
            higher is closer to the exact largest empty sphere and linearly
            more expensive. ESS relaxes the block afterwards, so the
            placement only has to be a reasonable starting point: raising this
            to 2048 costs 4.5-7.1x and returns the same population.
        p (float): Exponent of the toroidal L^p metric the probes are searched
            and relaxed in, ``geometry.P_MIN <= p <= 1``.
        search_mode (str): How ESS finds neighbours: ``'auto'`` (ESS chooses
            by size and dimension), ``'k_nn'`` or ``'radius'``.
        radius (float | None): Normalized interaction radius in ``(0, 1]``, a
            fraction of the torus diameter. None or ``0`` derives it.
        radius_target (int | None): Neighbours the derived radius should
            contain. None takes ESS's default.

            These four are forwarded only to engines that declare them in
            their `accepts`. The fitness terrain's own neighbourhood size is
            chosen by ESS (leave-one-out), so it is not a knob here.

        engine (Callable | None): The empty-space backend, called as
            `engine(samples, bounds, n=..., seed=..., ...)`. None selects
            EmptySpaceSearch, which places each probe on a blend of novelty
            and the attractiveness the position is *expected* to have, then
            relaxes the block under repulsion and attraction together.

            This is the only extension point, and the single one deliberately.
            Anything else -- a null that spends the same candidates without
            searching, some other placement rule -- is a control for an
            experiment, so it belongs to the harness running it rather than to
            a mode string here.

            Engines declare which extra keywords they accept via an `accepts`
            attribute; one without it receives only the four
            positional-equivalent arguments.
        diversity_weight (float): Trade-off between fitness (0.0) and spatial
            diversity (1.0) using crowding distance. The default is an interior
            optimum, not a corner: 26.7 at 0.0, 29.4 at 0.25, 24.0 at 0.5. It
            was measured under `selection='best'`; `'prob'` draws by the same
            blend, and `'maximin'` uses it as the size of its shortlist.
        scope (str): Empty-space scope per round: `'dual'` (local elite-box ESS
            first to place evaluated anchors inside the elite basin, then global
            full-bounds ESS for exploration), `'local'` (elite-box only), or
            `'global'` (full bounds only).
        local_fraction (float): Fraction of `n_pop` top-ranked anchors used to
            construct the local elite bounding box, in `(0, 1]`. Defaults to
            `0.25`.
        envelope_pad (float): Fractional padding added to each side of the
            local elite bounding box span, `>= 0.0`.
    Returns:
        np.ndarray: Optimized population of shape (n_pop, D), ordered by
        ascending score.

    See Also:
        oblesa_pool_size: how many points this will evaluate, from the knobs
        alone, without running anything.
    """
    rng = (
        np.random.default_rng(seed)
        if not isinstance(seed, np.random.Generator)
        else seed
    )

    if opp not in _OPP_MODES:
        raise ValueError(f"opp must be one of {_OPP_MODES}, got {opp!r}")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    if not 0.0 <= diversity_weight <= 1.0:
        raise ValueError(
            "diversity_weight is a mixing fraction and must lie in [0, 1], "
            f"got {diversity_weight}"
        )
    if force_weight < 0.0:
        raise ValueError(
            "force_weight is a fitness weight and must be >= 0, got "
            f"{force_weight}"
        )
    if k_cand < 1:
        raise ValueError(f"k_cand must be >= 1, got {k_cand}")
    if anchors is not None and anchors < 2:
        raise ValueError(f"anchors must be >= 2, got {anchors}")
    if not 0.0 <= elite_ratio < 1.0:
        raise ValueError(f"elite_ratio must be in [0, 1), got {elite_ratio}")
    if scope not in _ESS_SCOPES:
        raise ValueError(f"scope must be one of {_ESS_SCOPES}, got {scope!r}")
    if not 0.0 < local_fraction <= 1.0:
        raise ValueError(
            f"local_fraction must be in (0, 1], got {local_fraction}"
        )
    if envelope_pad < 0.0:
        raise ValueError(f"envelope_pad must be >= 0, got {envelope_pad}")
    if transform is not None and (scope == "global" or envelope_pad > 0.0):
        raise ValueError(
            "transform works on the unpadded elite box: it needs scope='local' "
            "or 'dual', and envelope_pad=0"
        )
    probe = _ess_engine if engine is None else engine
    bounds_arr = np.asarray(bounds, dtype=float)

    ran_pop, n_pop = _parse_population_arg(population, n_pop, bounds, rng)
    if n_pop < 1:
        raise ValueError(f"n_pop must be >= 1, got {n_pop}")

    if opp == "none":
        combined_samples = ran_pop
    else:
        combined_samples = np.vstack((ran_pop, _oppose(ran_pop, bounds, opp, rng)))
    n_ess = n_pop if n_ess is None else int(n_ess)
    if n_ess < 0:
        raise ValueError(f"n_ess must be >= 0, got {n_ess}")

    # The batch invariant, enforced rather than hoped for. Every objective
    # call below is a slice of `n_pop` rows, so a probe block that is not a
    # whole number of populations leaves a short final call -- which breaks
    # callers whose objective is sized for a fixed batch.
    if n_ess % n_pop:
        raise ValueError(
            f"the empty-space block must be a whole number of populations so "
            f"every objective call is exactly n_pop rows: n_ess={n_ess} "
            f"is not a multiple of n_pop={n_pop}"
        )

    # One call per `n_pop` rows, never a bigger block. Every optimizer here
    # evaluates a generation of exactly `n_pop`, and an objective may be
    # sized for it -- a simulator with a fixed job width, a model with a
    # pinned device batch, a licence metered per call. This stage is the
    # sampler population stacked with its opposition, so it is `2 * n_pop`
    # rows and used to go over in a single call.
    obl_scores = _score(combined_samples, objective, n_pop, n_jobs, solutions)

    # Only keywords the engine declares are forwarded. `ess.esa` declares
    # nothing and pushes anything it does not recognise into its metric
    # kernel, where it dies; this is what keeps it substitutable.
    accepts = getattr(probe, "accepts", frozenset())
    eng_kw = {}
    if "k_cand" in accepts:
        eng_kw["k_cand"] = k_cand
    # `force_weight` under whichever name the engine calls it: ESS calls it
    # `fitness_weight`, an external engine scoring a candidate cloud `lam`.
    if "fitness_weight" in accepts:
        eng_kw["fitness_weight"] = force_weight
    elif "lam" in accepts:
        eng_kw["lam"] = force_weight
    # The rest pass through under their own names.
    for name, value in (("p", p), ("search_mode", search_mode),
                        ("radius", radius), ("radius_target", radius_target),
                        ("anchors", anchors), ("elite_ratio", elite_ratio)):
        if name in accepts:
            eng_kw[name] = value

    def place(points: np.ndarray, point_scores: np.ndarray, box: np.ndarray) -> np.ndarray:
        # Measured, never inferred. Earlier-stage probes enter the next field
        # fit carrying their real evaluated scores.
        guide = {"scores": point_scores} if "scores" in accepts else {}
        return probe(points, box, n=n_ess, seed=rng, **guide, **eng_kw)

    # The pool *is* the anchor set: every stage probes against everything
    # placed so far (or within the elite bounding box for `local`) and hands
    # back points that are immediately evaluated and appended.
    population = combined_samples
    scores = obl_scores
    stages = ("local", "global") if scope == "dual" else (scope,)
    n_elites = max(2, round(local_fraction * n_pop))
    for _ in range(rounds if n_ess > 0 else 0):
        for stage in stages:
            if stage == "local" and transform is not None:
                elites = np.argsort(scores, kind="stable")[:n_elites]
                emp_pop = _probe_region(
                    transform, population, scores, elites, bounds_arr, place)
            elif stage == "local":
                step_box, step_idx = _local_box(
                    population, scores, bounds_arr, n_elites, envelope_pad
                )
                emp_pop = place(population[step_idx], scores[step_idx], step_box)
            else:
                emp_pop = place(population, scores, bounds_arr)

            emp_scores = _score(emp_pop, objective, n_pop, n_jobs, solutions)

            population = np.vstack((population, emp_pop))
            scores = np.concatenate((scores, emp_scores))

    idx = utils.select_indices(
        population=population,
        scores=scores,
        n_pop=n_pop,
        selection=selection,
        diversity_weight=diversity_weight,
        rng=rng,
    )

    return population[idx]
