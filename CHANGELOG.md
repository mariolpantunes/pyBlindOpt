# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][keepachangelog], and this project
adheres to [Semantic Versioning][semver], with the pre-1.0 caveat that the minor
number carries breaking changes.

[keepachangelog]: https://keepachangelog.com/en/1.1.0/
[semver]: https://semver.org/spec/v2.0.0.html

## [Unreleased]

## [0.8.3] - 2026-12-31

### Fixed

- `selection="prob"` always keeps the best point. The draw could miss it: with
  30 members out of 120 candidates it did in more than half of the cases.

## [0.8.2] - 2026-12-31

### Fixed

- `utils.HLCSampler` and `utils.CVTSampler` return C-ordered arrays, like every
  other sampler. Reading a `SolutionTracker` that held only their points raised
  `ValueError`.

## [0.8.1] - 2026-12-28

Elite-box transforms are extensible, and the stagnation callback can be tuned to
each optimizer. Runs with default settings return the same results as in 0.8.0.

### Added

- `transforms.Transform`, the abstract base class of elite-box transforms, and
  `transforms.MarginalTransform`, its base for one monotone map per coordinate.
  Subclass either to add a transform. `KumaraswamyTransform` is now one of them,
  and `IdentityTransform` is the one without a warp.
- `transform=` on `init.oblesa` (local stage, off by default) and on
  `callback.StagnationExploration` (Kumaraswamy by default). Both take any
  `Transform` instance.
- `mode=` on `callback.StagnationExploration`: `'exploration'` (full bounding
  box), `'exploitation'` (elite bounding box) or `'both'` (default).
- More of `callback.StagnationExploration` can be tuned per optimizer: `min_keep`,
  `min_elites`, `selection`, and the ESS options `search_mode`, `radius`,
  `radius_target`, `anchors` and `elite_ratio`, named as in `init.oblesa`.

### Changed

- `callback.GuidedRestart` is now `callback.StagnationExploration`: it replaces
  only the worst members, so it is not a restart. The old name still works and
  will be removed in 0.9.0.

## [0.8.0] - 2026-12-28

A callback now reports what it did, and the optimizer decides what that costs.
Evaluations spent by callbacks are part of the run's budget. Seeded runs whose
callbacks spend no evaluations return the same results as in 0.7.1.

### Added

- `CallbackResult.scores` and `CallbackResult.n_evals`: a callback that measured
  its own points hands over the scores, and they are not evaluated again.
- `pyBlindOpt.solutions.SolutionTracker`, a bounded memory of every evaluated
  solution, rejected ones included. `Optimizer` and all objective-aware
  initializers accept it as `solutions=`.
- `callback.GuidedRestart`, which restarts the worst members of a stalled run
  inside and outside the box of the best solutions, guided by the tracker.
- `callback.ProgressTrigger`, which compares the gain over the last window with
  the window before it, so it depends on neither the offset nor the scale of the
  objective.
- `pyBlindOpt.transforms.KumaraswamyTransform`, the elite-box map used by
  `GuidedRestart`.
- `Optimizer._epoch_evals(epoch)`, a hook for algorithms that do not evaluate
  exactly one population per epoch.

### Changed

- **Breaking:** evaluations made by callbacks, or by the optimizer on their
  edits, are paid with the last epochs of the run. They used to be added on top
  of `n_iter`. This affects every callback that edits the population. `n_iter`
  shrinks on the optimizer when that happens.

### Deprecated

- `callback.EmptySpaceMutation`, to be removed in 0.9.0. Use `GuidedRestart`.

## [0.7.1] - 2026-12-23

Optimizers now follow population edits made by callbacks. Seeded runs without
such edits return the same results as in 0.7.0, except `ArtificialBeeColony`
where it previously lost its best solution.

### Added

- `Optimizer._on_population_edit(rows)`, a hook called after a callback edit is
  committed, for optimizers that keep state per individual.
- `test/test_optimizer_contract.py`, which checks every optimizer and every DE
  policy against the contract of the base class.

### Fixed

- `ParticleSwarmOptimization` ignored callback edits: an injected solution never
  reached the global best, and a moved particle kept its old personal best and
  velocity and was pulled back. Moved particles now restart from the new point.
- `GWO` and `EGWO` returned the current alpha instead of the best solution found,
  so a callback that replaced the alpha with a worse wolf lost the best.
- `ArtificialBeeColony` could abandon a source improved in the same epoch without
  recording it, which lost the best solution for a small `limit`.
- `ArtificialBeeColony` kept the failure count of a source that a callback had
  replaced.
- `ArtificialBeeColony` evaluated scouts twice, the first time in a batch smaller
  than `n_pop`. It now makes only `n_pop`-row calls and fewer evaluations.

## [0.7.0] - 2026-12-11

Dual-scope OBLESA, pure-NumPy SOTA samplers and OBL initializers, structured
Callback API, typed DE configuration, and Andean Condor Algorithm.

### Added

- Andean Condor Algorithm (`AndeanCondorAlgorithm`, `andean_condor_algorithm`).
- Dual-scope ESS (`scope="dual" | "local" | "global"`, `local_fraction=0.25`,
  `envelope_pad=0.0`) in `init.oblesa` and `init.oblesa_pool_size`, running a
  local elite-box ESS stage followed by a global full-bounds ESS stage per
  round.
- Pure-NumPy SOTA samplers in `pyBlindOpt.utils`: `SobolSampler` (LMS scrambling
  and $O(dn)$ arbitrary-dimension generator), `MaximinLHSSampler`, `CVTSampler`,
  and shared stratified anchor selection (`utils.select_anchors`).
- Additional OBL initializers in `pyBlindOpt.init`:
  `quasi_reflected_opposition_based`, `generalized_opposition_based`,
  `centroid_opposition_based`, `round_init`, `uniform_engine`, and `opp` modes
  `'quasi_reflected'`, `'generalized'`, `'centroid'` in `oblesa`.
- Structured Callback API in `pyBlindOpt.callback`: `CallbackResult`,
  `PeriodicTrigger`, `ProbabilisticTrigger`, `StagnationTrigger`, `Callback`
  alias, and `EmptySpaceMutation` (with `scope='envelope' | 'global' | 'adaptive'`,
  `accept='better' | 'always'`, `full_batch`, `anchors`, `elite_ratio`).
- Typed Differential Evolution configuration (`Mutation`, `Crossover`,
  `Adaptation`, `Variant` in `pyBlindOpt.de`) with unambiguous variant spelling
  support.
- Stratified anchor subsampling (`anchors`, `elite_ratio`) on `init.oblesa`.

### Changed

- **Breaking:** Requires `EmptySpaceSearch>=0.8.4`.
- **Breaking:** `init.oblesa` defaults to `scope="dual"` (`local_fraction=0.25`,
  `envelope_pad=0.0`), evaluating `4 * n_pop` candidates per single round
  (`oblesa_pool_size` updated to match); pass `scope="global"` for the previous
  3N single-stage behavior.
- Consolidated packaging metadata and pinned dev toolchain into
  `pyproject.toml` (Python 3.12 and 3.14 CI).
- Optimized `EarlyStopping`, `PatienceStopping`, and `ClampBounds` callbacks
  (removed `warnings` overhead, added validation, fast-path `None`,
  `CallbackResult`, `trigger`, and `full_batch`).

### Removed

- **Breaking:** Removed `opp_ess` from `init.oblesa` and `init.oblesa_pool_size`.
- Removed `setup.cfg` and `requirements.txt` in favor of `pyproject.toml`.

### Fixed

- Fixed in-place population restoration in `Optimizer._process_callbacks` when
  `EmptySpaceMutation` rejects moves under `accept='better'`.

## [0.6.0] - 2026-12-03

OBLESA moves to EmptySpaceSearch 0.8.

### Added

- `oblesa(p=...)`: the toroidal $L^p$ metric of ESS.
- Non-finite scores no longer stop the initialization.

### Changed

- **Breaking:** Requires `EmptySpaceSearch>=0.8.2`. Earlier pyBlindOpt
  releases declare no upper bound and raise `TypeError` in `oblesa` with
  ESS 0.8.
- **Breaking:** `force_weight` is ESS's `fitness_weight`, default 1.0 (was 0.5,
  a force scale refused at 2.5). Results of the two scales are not comparable.
- **Breaking:** Defaults `search_mode='auto'` and `radius=None`.

### Removed

- **Breaking:** `oblesa` drops `k_att`, `att_power`, `att_search_mode` and
  `att_radius`. ESS builds the fitness terrain itself and chooses its
  neighbourhood.

### Fixed

- The benchmark harness refused its own unguided arms (`ob_null_*`, `ob_a000_*`)
  because their attraction model is `None`.
- joblib 1.6 no longer vendors cloudpickle: closures and lambdas run on
  processes again.

## [0.5.0] - 2026-08-28

Search mode forwarding, `rounds=1` default, and a CI-matching venv hook.

### Changed

- **Breaking:** Requires `EmptySpaceSearch>=0.7.1`; `radius_target` defaults to
  `None` (using ESS's per-mode default).
- `search_mode`, `radius`, `radius_target`, `att_search_mode` and `att_radius`
  reach ESS through `_ess_engine`.
- `rounds` defaults to `1` (OBLESA as published).
- Added the `venv-matches-ci` pre-commit hook.

## [0.4.0] - 2026-08-06

Maintenance: the packaging metadata is now checked rather than hand-kept, the
lint gate covers the whole repository, and the empty-space stage is ESS alone.

### Changed

- **Breaking:** Requires Python 3.12. The library is current and there is no
  reason to hold it back three releases; CI runs 3.12 and 3.14.
- **Breaking:** `force` accepts only `'guided'` / `'ess'`. The `'repulsive'`
  and `'uniform'` levels went with the module above. A control for an experiment
  belongs to the harness running it and goes in through `engine=`.
- **Breaking:** `att_model` defaults to `'auto'`, following EmptySpaceSearch
  0.5.1. It cross-validates the attractiveness models on the pool that was
  already evaluated, so it costs no objective calls.
- **Breaking:** Requires `EmptySpaceSearch>=0.5.1`, and states `numpy>=2.0.0`,
  which is what ESS has required all along.
- **CI lints `src test examples`, not `src`.** The narrower gate reported green
  over 33 errors in tracked files; `basedpyright` now covers the same three,
  which is what found the callback bug below.
- `Optimizer.optimize` and the four `Sampler.sample` implementations are
  documented; pdoc rendered them blank before.
- README documents the class interface — roughly half the public API, and
  previously absent.

### Removed

- **Breaking:** `pyBlindOpt.emptyspace` removed. `dart_esa` and `random_esa`
  were a stand-in used to test whether OBLESA was worth pursuing before ESS was
  ready.
- **Breaking:** Per-module `__version__`, `__email__`, `__url__` and
  `__status__` are gone. They live in `pyBlindOpt/__init__.py` only.

### Fixed

- **`pyBlindOpt.__version__` reported the wrong version.** 0.3.0 shipped saying
  `0.2.0`; eighteen modules said `0.2.0`, one `0.1.0`, one `0.3.0`. It is now
  read from the installed distribution, so there is one copy and it cannot
  drift. `test_packaging.py` asserts it against `setup.cfg`.
- **`__email__` was `mario.antunes@ua.com`**, a domain that does not exist, in
  all twenty modules. It is `mario.antunes@ua.pt`, and the test pins it to what
  `setup.cfg` publishes.
- **`requirements.txt` said `numpy>=1.6.4`** against `setup.cfg`'s
  `numpy>=1.26.4` — two decades apart — and the `tqdm` floors also disagreed.
- **`examples/tune_oblesa.py` passed `callback=stopper.callback`**, which
  `EarlyStopping` does not have; it defines `__call__`. The tuner raised
  `AttributeError` on every run. Caught by widening the type gate.
- `CITATION.cff` was titled `optimization` and carried no version, repository,
  license or release date, so the released version could not be cited from it.

## [0.3.0] - 2026-08-06

OBLESA on the ESS backend. Brought the OBLESA initializer onto the production
EmptySpaceSearch backend and fixed two defects that were distorting every
measurement taken through it.

### Changed

- **Breaking:** `force_weight` changed units, `8.0` -> `0.5`:
  EmptySpaceSearch's `attraction_weight`, which scales a pairwise force bounded
  by a collapse condition and is refused at or above 2.5.
- **Breaking:** `k_cand` `2048` -> `64`, ESS's own `init_pool`. At `n_pop=30` on
  rastrigin: 4.5-7.1x faster, bit-identical population at d=32, 64 and 100.
- **Breaking:** `compute_crowding_distance` returns different values at every
  dimension, so any tuning of `diversity_weight` against the old function needs
  redoing.

### Removed

- **Breaking:** `emptyspace.fitness_dart_esa` removed; `force='guided'`
  resolves to `ess.esa`.

### Fixed

- **Crowding distance saturated with dimension.** The `np.inf` endpoint rule is
  NSGA-II's, for a 2-3 objective front; across a `D`-dimensional decision space
  it marks up to `2*D` points — 88% of a 120-candidate pool at `D=100`, which
  then collapsed to one shared constant.
- **The guided engine carried a toroidal metric into its fitness surrogate**,
  asserting the objective is periodic. Removed with the engine.

[Unreleased]: https://github.com/mariolpantunes/pyBlindOpt/compare/v0.8.3...HEAD
[0.8.3]: https://github.com/mariolpantunes/pyBlindOpt/compare/v0.8.2...v0.8.3
[0.8.2]: https://github.com/mariolpantunes/pyBlindOpt/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/mariolpantunes/pyBlindOpt/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/mariolpantunes/pyBlindOpt/compare/v0.7.1...v0.8.0
[0.7.1]: https://github.com/mariolpantunes/pyBlindOpt/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/mariolpantunes/pyBlindOpt/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/mariolpantunes/pyBlindOpt/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/mariolpantunes/pyBlindOpt/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/mariolpantunes/pyBlindOpt/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/mariolpantunes/pyBlindOpt/releases/tag/v0.3.0
