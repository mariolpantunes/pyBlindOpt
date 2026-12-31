# <img src="assets/logo.svg" alt="logo" width="128" height="128" align="middle"> pyBlindOpt

![PyPI - Version](https://img.shields.io/pypi/v/pyBlindOpt)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/pyBlindOpt)
![GitHub License](https://img.shields.io/github/license/mariolpantunes/pyBlindOpt)
![GitHub Actions Workflow Status](https://img.shields.io/github/actions/workflow/status/mariolpantunes/pyBlindOpt/main.yml)
![GitHub last commit](https://img.shields.io/github/last-commit/mariolpantunes/pyBlindOpt)

**pyBlindOpt** is a library that implements several derivative-free optimization algorithms (including genetic and evolutionary methods).

Currently, it implements fourteen different algorithms:

1.  **Random Search (RS)**: A baseline optimization method that iteratively generates candidate solutions from the search space according to a specified probability distribution (usually uniform) and records the best solution found. It serves as a benchmark for comparing the performance of more complex algorithms.
2.  **Hill Climbing (HC)**: A mathematical optimization technique belonging to the family of local search algorithms. It is an iterative method that starts with an arbitrary solution and attempts to find a better one by making incremental changes to the current solution.
3.  **Simulated Annealing (SA)**: A probabilistic technique for approximating the global optimum of a given function. It is a metaheuristic designed to escape local optima by allowing "uphill" moves (worse solutions) with a probability that decreases over time (simulating the cooling process of metallurgy).
4.  **Genetic Algorithm (GA)**: A metaheuristic inspired by the process of natural selection that belongs to the larger class of evolutionary algorithms (EA). GA generates high-quality solutions by relying on biologically inspired operators such as mutation, crossover, and selection.
5.  **Differential Evolution (DE)**: A population-based method that optimizes a problem by iteratively improving a candidate solution with regard to a given measure of quality. It makes few to no assumptions about the problem being optimized and is effective for searching very large spaces of candidate solutions. See [Differential Evolution variants](#differential-evolution-variants) for the mutation strategies and adaptation policies available.
6.  **Particle Swarm Optimization (PSO)**: A computational method that optimizes a problem by iteratively improving a candidate solution (particle) with regard to a given measure of quality. Particles move around the search space according to simple mathematical formulas involving their position and velocity. Each particle's movement is guided by its local best-known position and the global best-known position in the search space.
7.  **Grey Wolf Optimization (GWO)**: A population-based metaheuristic algorithm that simulates the leadership hierarchy (Alpha, Beta, Delta, and Omega) and hunting mechanism of grey wolves in nature.
8.  **Enhanced Grey Wolf Optimization (EGWO)**: An advanced variant of the standard GWO that incorporates mechanisms to better balance exploration and exploitation. This modification helps prevent the algorithm from stagnating in local optima, improving convergence speed and solution quality in complex landscapes.
9.  **Artificial Bee Colony (ABC)**: Simulates the foraging behavior of honey bees. The colony consists of employed bees (who exploit food sources), onlooker bees (who select sources based on quality), and scout bees (who find new random sources).
10. **Firefly Algorithm (FA)**: Inspired by the flashing behavior of fireflies. Fireflies are attracted to each other based on brightness (fitness), but the attractiveness decreases with distance, simulating light absorption.
11. **Harris Hawks Optimization (HHO)**: Mimics the cooperative hunting behavior of Harris' hawks, featuring distinct exploration and exploitation phases (like soft and hard besieges) controlled by the prey's escaping energy.
12. **Cuckoo Search (CS)**: Based on the brood parasitism of cuckoos. It uses Lévy flights for global exploration to generate new eggs and simulates nest abandonment to avoid local optima.
13. **Honey Badger Algorithm (HBA)**: Mimics the intelligent foraging behavior of honey badgers, switching between a "digging" phase (using smell intensity) and a "honey" phase (following a guide bird).
14. **Andean Condor Algorithm (ACA)**: Alternates between multiscale coordinate intensification and half-vector uniform exploration via rank-based partitioning with stochastic status inversion and greedy acceptance.

All algorithms take advantage of the [joblib](https://joblib.readthedocs.io/en/latest/) library to parallelize objective function evaluations and cache results for improved performance.

> **Note:** The code has been optimized to a certain degree but was primarily created for educational purposes. Please consider libraries like [pymoo](https://pymoo.org/) or [SciPy](https://scipy.org/) if you require a production-grade implementation. Regardless, reported issues will be fixed whenever possible..

## Differential Evolution variants

DE is configured along two independent axes, because the literature's adaptive
methods do not add new mutations -- they choose among the ones already there.

**`variant="base/n/crossover"`** selects the mutation and the recombination:

| base | mutation |
| --- | --- |
| `rand/1` | `v = r1 + F(r2 - r3)` -- standard, good diversity |
| `best/1` | `v = best + F(r1 - r2)` -- greedy, converges fast |
| `rand/2`, `best/2` | two difference vectors; more robust, slower |
| `current-to-best/1` | `v = x + F(best - x) + F(r1 - r2)` -- rotationally invariant |
| `current-to-pbest/1` | as above, but toward a draw from the fittest `p` fraction rather than the single best (JADE's mutation) |
| `current-to-rand/1` | rotationally invariant, exploratory |

with `bin` (independent gene swaps) or `exp` (a contiguous block) as the
crossover.

**`policy=`** selects how `F`, `cr` and the strategy are chosen each
generation:

| policy | behaviour |
| --- | --- |
| `"fixed"` (default) | constant `F` and `cr`, one strategy -- classical DE |
| `"archive"` | JADE's external archive of defeated parents, widening the pool the subtracted difference vector is drawn from |
| `"jade"` | the archive plus `F` and `cr` learned from the values that produce survivors |
| `"shade"` | JADE with a memory of `h` settings instead of one running mean, updated by improvement-weighted means, and `p` drawn per individual |
| `"lshade"` | SHADE plus a population that shrinks linearly as the budget is spent. **Changes `n_pop` mid-run** — see the warning below |
| `"code"` | three trials per individual from three fixed strategies, best of the triple survives; adapts nothing, and costs **three evaluations per generation** |
| `"sade"` | learns a probability for each strategy in a pool from how often each produced a survivor, over a rolling window |
| `"ensemble"` | a pool of strategies and parameters, one triple per individual, **kept while it succeeds and resampled when it fails** |

> **`"lshade"` changes the population size while the run is in progress.**
> Every other policy holds `n_pop` constant, which is what lets a generation
> be one batch of agents held connected together. L-SHADE deletes the worst
> individuals as the budget is consumed, so the batch shrinks toward 4. If
> anything binds a resource per individual, use `"shade"` instead — the same
> algorithm without the reduction.

```python
from pyBlindOpt.de import differential_evolution

# JADE's mutation: each individual pulled toward its own draw from the top 10%
best, score = differential_evolution(
    objective, bounds, variant="current-to-pbest/1/bin", p=0.1)

# let the population find the strategy and parameters that suit the landscape
best, score = differential_evolution(objective, bounds, policy="ensemble")
```

`current-to-pbest/1` exists because pulling every individual toward the *same*
point is what makes `current-to-best/1` converge prematurely; pulling each
toward a different good point keeps the population spread. It is bracketed by
two variants already in the table -- `p` below `1/N` is exactly
`current-to-best/1`, and `p = 1` draws from the whole population.

The ensemble matters on multimodal landscapes, where no single strategy is
right for the whole run. Measured on rastrigin at `d=5`, 40 individuals, 250
generations, 8 seeds: the ensemble reached the optimum on **every** seed,
where `best/1/bin` had a median of 1.99 and a worst case of 5.97.

### What to choose

There is no arm that wins everywhere, and the differences are large enough
to matter. Median of 25 seeds, `d=10`, 40 individuals, 300 generations:

| function | `best/1` (default) | p-best | p-best + archive | JADE | SHADE |
| --- | --- | --- | --- | --- | --- |
| sphere | **9.0e-43** | 2.1e-32 | 6.8e-27 | 3.8e-16 | 2.4e-19 |
| rastrigin | 7.96 | 9.94 | 12.44 | 0.0031 | **0.00015** |
| ackley | 1.0e-10 | **4.0e-15** | 6.5e-13 | 2.8e-07 | 2.2e-09 |
| griewank | 0.0984 | **0.0148** | 0.0156 | 0.0342 | 0.0334 |
| rosenbrock | 6.77 | 6.93 | 2.51 | 0.95 | **4.1e-05** |
| levy | 0.0895 | **3.8e-30** | 6.4e-26 | 1.7e-14 | 4.8e-18 |
| zakharov | **3.3e-20** | 7.0e-16 | 7.7e-13 | 2.2e-11 | 1.7e-16 |
| dixon_price | **0.667** | 0.667 | 0.667 | 0.667 | 0.667 |
| styblinski_tang | -363.4 | **-391.7** | -391.7 | -391.7 | -391.7 |

The pattern is consistent: **the default is best where the landscape rewards
greed and worst where it punishes it.** `best/1/bin` reaches machine
precision on sphere and zakharov, and is the only arm that fails outright --
7.96 on rastrigin and -363.4 on styblinski_tang, where every other arm finds
-391.7.

**JADE wins exactly where the default fails**, by 2500x on rastrigin and 7x
on rosenbrock, and pays for it with precision on the easy functions: its
heavy-tailed `F` keeps large steps available, which is what escapes local
optima and also what stops it converging to 1e-40 on a bowl.

**SHADE dominates JADE** on this grid: better on seven functions, tied on the
two where every adaptive arm reaches the same answer, worse on none. The
margin is largest on rosenbrock, 0.95 to 4.1e-05, whose curved valley is
exactly the case where one running mean is the wrong model -- the `F` that
works along the valley is not the `F` that works across it, and JADE has only
one number to hold both. A memory of six can hold both, and individuals keep
drawing from whichever slot suits them.

It also recovers much of what JADE gave up for that robustness: three orders
of magnitude on sphere and five on zakharov, without losing rastrigin. It does
not reach `best/1`'s 9.0e-43 on a bowl, and nothing adaptive will -- keeping
large steps available is the cost of being able to escape.

The archive is worth a note of its own. On its own it is mostly *harmful* --
it made rastrigin worse, 9.94 to 12.44 -- because it buys diversity among
difference vectors and unimodal landscapes want the opposite. Combined with
the adaptation it is part of the arm that wins rastrigin outright. It is a
component of JADE, not a standalone upgrade.


## Installation

The library can be installed directly from GitHub by adding the following dependency to your `pyproject.toml`:

```bash
dependencies = ["pyBlindOpt @ git+https://github.com/mariolpantunes/pyBlindOpt@main"]
```

Alternatively, you can install a specific version from PyPI:

```bash
pyBlindOpt>=0.8.2
```

## Examples

### Simple Example

This example demonstrates how to run a basic optimization using **Simulated Annealing** on the Sphere function.

```python
import numpy as np
import pyBlindOpt

# 1. Define the search space (2 Dimensions, range -5.0 to 5.0)
bounds = np.array([[-5.0, 5.0]] * 2)

# 2. Run the optimization
# Usage: pyBlindOpt.simulated_annealing(objective, bounds, ...)
best_pos, best_score = pyBlindOpt.simulated_annealing(
    objective=pyBlindOpt.functions.sphere,
    bounds=bounds,
    n_iter=100,
    verbose=True
)

print(f"Best Position: {best_pos}")
print(f"Best Score: {best_score}")

```

### Advanced Example

This example demonstrates a complex workflow:

1. Initializing a reproducible random number generator (RNG).
2. Creating a **Hyper-Latin Cube Sampler (HLC)** bound to that RNG.
3. Generating an initial population using **Opposition-Based Learning (OBL)** combined with the HLC sampler.
4. Optimizing using **Grey Wolf Optimization (GWO)**, ensuring the custom population and RNG are passed through.

```python
import numpy as np
import pyBlindOpt

# 1. Setup reproducible RNG
seed = 42
rng = np.random.default_rng(seed)

# 2. Define Problem
bounds = np.array([[-100.0, 100.0]] * 10) # 10 Dimensions
objective = pyBlindOpt.functions.rastrigin
n_pop = 20

# 3. Create Sampler (Hyper-Latin Cube)
sampler = pyBlindOpt.utils.HLCSampler(rng)

# 4. Generate Initial Population using Opposition-Based Learning
# Passing 'sampler' as the population argument tells OBL how to sample the base set
initial_pop = pyBlindOpt.init.opposition_based(
    objective=objective,
    bounds=bounds,
    population=sampler,  # Use HLC for the random part of OBL
    n_pop=n_pop,
    seed=rng
)

# 5. Run GWO with the custom population and shared RNG
best_pos, best_score = pyBlindOpt.grey_wolf_optimization(
    objective=objective,
    bounds=bounds,
    population=initial_pop, # Pass the OBL-optimized population
    n_iter=200,
    n_pop=n_pop,
    verbose=True,
    seed=rng  # Pass the same RNG to ensure reproducibility of GWO internals
)

print(f"Best Position: {best_pos}")
print(f"Best Score: {best_score}")

```

### The class interface

Every algorithm ships in two forms. The functions above run a search and hand
back the answer; the classes keep the search itself, which is what you want
when the run is the object of interest rather than its result — inspecting the
population mid-run, subclassing an operator, or holding state across calls.

```python
import numpy as np
import pyBlindOpt
from pyBlindOpt.callback import EarlyStopping

bounds = np.array([[-5.12, 5.12]] * 10)

stopper = EarlyStopping(threshold=1e-6)   # a callback is any callable
optimizer = pyBlindOpt.DifferentialEvolution(
    objective=pyBlindOpt.functions.rastrigin,
    bounds=bounds,
    policy="jade",          # adapt F and CR from the run's own success history
    n_pop=50,
    n_iter=500,
    callback=stopper,
    seed=42,
)

best_pos, best_score = optimizer.optimize()

# The run is still there afterwards, which is the point of the class form.
print(f"stopped at generation {stopper.epoch}, best {best_score:.3e}")
print(f"final population: {optimizer.pop.shape}")
```

`optimize()` runs a fixed loop — update per-epoch parameters, generate
offspring, clip, evaluate, select, update the incumbent, run callbacks, log —
and each algorithm supplies the operators. Subclass `Optimizer` and implement
`_generate_offspring`, `_selection`, `_update_best` and `_update_iter_params`
to add one; everything else (bounds, caching, parallel evaluation, history,
callbacks, seeding) is inherited.

If the algorithm keeps state per individual, such as a personal best or a
failure count, also implement `_on_population_edit(rows)`. It is called when a
callback has replaced those individuals, so the state can be reset with them.

Evaluations made by a callback, or by the optimizer on a callback's edit, belong
to the budget of the run: the optimizer pays for them with its last epochs. If an
algorithm does not evaluate exactly `n_pop` points per epoch, implement
`_epoch_evals(epoch)` so that the price is right.

Construct with `debug=True` and `optimize()` returns
`(best_pos, best_score, history)` instead of the pair.

### Unlocking a stalled run

`StagnationExploration` repeats the exploration of the initialization once progress
stops, using everything evaluated so far. Half of its candidates go inside the
box of the best solutions and half outside it, and the best of them replace the
worse half of the population. One `SolutionTracker` is shared by the
initializer, the optimizer and the callback, so points that selection rejected
still guide the new ones.

```python
import numpy as np
import pyBlindOpt
from pyBlindOpt.callback import StagnationExploration, ProgressTrigger
from pyBlindOpt.solutions import SolutionTracker

bounds = np.array([[-5.12, 5.12]] * 10)
objective = pyBlindOpt.functions.rastrigin

tracker = SolutionTracker(bounds, seed=1)
population = pyBlindOpt.init.oblesa(
    objective, bounds, n_pop=30, seed=1, solutions=tracker)
explore = StagnationExploration(
    objective, bounds, solutions=tracker, seed=1,
    trigger=ProgressTrigger(window=40))       # about a fifth of the run

best, score = pyBlindOpt.differential_evolution(
    objective, bounds, population=population, n_iter=200, seed=1,
    solutions=tracker, callback=explore)
```

`mode` selects what happens in a stall: `"exploration"` searches the full
bounding box, `"exploitation"` the bounding box of the elites through `transform`,
and `"both"` (default) splits the candidates by `exploit_fraction`. The trigger,
the transform, how much is replaced and every ESS option are arguments too, so the
callback can be tuned to each optimizer:

```python
from pyBlindOpt.transforms import IdentityTransform

explore = StagnationExploration(
    objective, bounds, solutions=tracker, seed=1,
    trigger=ProgressTrigger(window=20, ratio=0.05),   # react earlier
    mode="exploitation", transform=IdentityTransform(),
    keep_fraction=0.8, accept="better",               # disturb the population less
    fitness_weight=0.5, anchors=512)                  # ESS placement
```

The callback returns the scores it measured, so nothing is evaluated twice, and
its evaluations are paid with epochs. An event costs tens of milliseconds with a
few hundred tracked solutions and about a second with 8000; a smaller
`SolutionTracker(max_size=...)` makes it cheaper.

### OBLESA — opposition plus empty-space search

`init.oblesa` builds a candidate pool from opposition and empty-space stages
and selects the population out of it. By default (`scope="dual"`), each round
places probes inside the elite bounding box first and then across the full
bounds (`4N` candidates for `rounds=1`; pass `scope="global"` for `3N`):

```
P_0      <- sample                         n_pop points
P_obl    <- oppose(P_0)          `opp`     n_pop points
P_local  <- probe elite box      `scope`   n_ess points   (local_fraction=0.25)
P_global <- probe full bounds    `scope`   n_ess points
return select(P_0 u P_obl u P_local u P_global)  `selection`
```

Opposition covers the reflection of what was sampled; the empty-space stages
probe what neither block reached. Nothing is reserved — the probes compete on
merit with everything else, so a discarded probe means the search found an
unpromising region cheaply, which is the mechanism working rather than failing.

```python
import numpy as np
import pyBlindOpt

bounds = np.array([[-5.0, 5.0]] * 30)
objective = pyBlindOpt.functions.rastrigin
rng = np.random.default_rng(42)

pool_size = pyBlindOpt.init.oblesa_pool_size(n_pop=30, scope="dual", rounds=1)
population = pyBlindOpt.init.oblesa(
    objective, bounds,
    n_pop=30,
    opp="quasi",             # stochastic opposition, between centre and reflection
    scope="dual",            # local elite-box ESS -> global full-bounds ESS
    local_fraction=0.25,     # top 25% of n_pop anchors form the elite box
    envelope_pad=0.0,        # padding fraction around the elite box
    transform=None,          # or any transforms.Transform, e.g. KumaraswamyTransform()
    force_weight=1.0,        # weight of the fitness terrain (ESS `fitness_weight`); 0 = novelty only
    p=1.0,                   # exponent of the toroidal L^p metric, at most 1
    selection="best",        # greedy over fitness blended with crowding
    diversity_weight=0.25,
    seed=rng,
)

best, score = pyBlindOpt.differential_evolution(
    objective, bounds, population=population, n_pop=30, n_iter=200, seed=rng)
```

`transform=` warps the elite box so that probes follow the elites; `StagnationExploration`
takes the same argument. A new transform is a subclass of `Transform`, or of
`MarginalTransform` when it maps each coordinate on its own:

```python
import numpy as np
from pyBlindOpt.transforms import MarginalTransform

class PowerTransform(MarginalTransform):
    """t**a, with `a` mapping the weighted mean of the elites to 0.5."""

    def _fit_unit(self, t, w):              # elites in (0, 1), weights by rank
        self.a = np.log(0.5) / np.log(np.clip(w @ t, 0.15, 0.85))

    def _forward(self, t):                  # CDF of each column
        return t ** self.a

    def _inverse(self, u):                  # its inverse
        return u ** (1.0 / self.a)
```

Additional pure-NumPy samplers (`SobolSampler`, `MaximinLHSSampler`,
`CVTSampler`), opposition initializers (`quasi_reflected_opposition_based`,
`generalized_opposition_based`, `centroid_opposition_based`, `round_init`), and
structured callbacks (`StagnationExploration`, `CallbackResult`, `ProgressTrigger`,
`PeriodicTrigger`, `ProbabilisticTrigger`, `StagnationTrigger`) are available in
`pyBlindOpt.utils`, `pyBlindOpt.init`, and `pyBlindOpt.callback`.

The probe block is placed and relaxed by [EmptySpaceSearch][ess], which is a
hard dependency — it is the empty-space stage, not an option beside others.
Controls for an experiment (a null that spends the same candidates without
searching, say) go in through `engine=` and belong to the harness running the
comparison.

[ess]: https://github.com/mariolpantunes/ess

> **`force_weight` changed meaning in 0.6.0** (EmptySpaceSearch 0.8), and values
> tuned before then do not carry over. It is now ESS's `fitness_weight`.

## Development

The checks in CI also run at commit time:

```bash
pip install pre-commit
pre-commit install
```

That gates each commit on ruff, basedpyright, vulture and the unit tests --
the same four the GitHub Action runs, reading the same `pyproject.toml`, so a
commit that passes locally passes there. `pre-commit run --all-files` checks
the tree without committing.

## Documentation

This library is documented using Google-style docstrings.
The full documentation is built and published from `main` by the
`docs` workflow, and lives [here](https://mariolpantunes.github.io/pyBlindOpt/).

To preview it locally:

```bash
pdoc --math -d google src/pyBlindOpt
```

## Authors

  * **Mário Antunes** - [mariolpantunes](https://github.com/mariolpantunes)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
