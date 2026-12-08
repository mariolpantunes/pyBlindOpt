# pyBlindOpt Specification — Evaluation Contract, OBLESA & EmptySpaceMutation

This document defines the public contracts and APIs for:
1. The **fixed `n_pop` batch evaluation invariant** (required by live neuro-evolution demos).
2. **`pyBlindOpt.init.oblesa`** (aligned with `EmptySpaceSearch >= 0.8.4` and `torann >= 0.9.0`).
3. **`pyBlindOpt.callback.EmptySpaceMutation`** (ESS-guided worst-fraction replacement callback).
4. **Measured performance profile and open bottlenecks/issues.**

---

## 1. Core Invariant: Fixed `n_pop` Batch Evaluation

`pyBlindOpt` supports live neuro-evolution demos where the objective function evaluates a
match or simulation requiring **all `n_pop` agents connected simultaneously**. Therefore,
evaluating in fixed batches of `n_pop` rows is **part of the specification, not a bug**:

- **Optimizers:** Every call to `Optimizer.evaluate(X)` during a standard generation passes
  exactly `n_pop` rows (`X.shape == (n_pop, D)`). Multi-batch methods (e.g. `hho`, `de`
  with `variant='code'`) make multiple `n_pop`-sized calls rather than one `k * n_pop` call
  or row-by-row calls. Verified by `test/test_eval_groups.py`.
- **Initializers:** `opposition_based`, `quasi_opposition_based`, `quasi_reflected_opposition_based`,
  `generalized_opposition_based`, `centroid_opposition_based`, and `oblesa` slice every
  objective evaluation into exact `n_pop`-row chunks (including when `n_rounds > 1`). `oblesa`
  rejects any `(n_ess, opp_ess)` combination whose probe block is not a multiple of `n_pop` up
  front (`ValueError`).
- **Documented Exceptions (explicitly declared, not regressions):**
  - `cuckoo_search` (`cs`): its abandonment step evaluates only the abandoned subset
    (`pa * n_pop` rows); padding to `n_pop` would waste ~60% of evaluations.
  - `differential_evolution(policy='lshade')`: linear population reduction shrinks the batch
    size over epochs down to 4. Use `policy='shade'` when a fixed `n_pop` batch is required.
  - `Optimizer._process_callbacks` with partial-population mutations (such as
    `EmptySpaceMutation` with `fraction < 1.0`): re-evaluates only the `m < n_pop` modified
    rows (see Issue 1 below).

---

## 1.5 Sampler vs. Initializer Placement Criterion (Pure-NumPy Policy)

All samplers and initializers in `pyBlindOpt` are implemented in **pure NumPy** (avoiding heavy
dependencies such as SciPy) and placed according to whether they evaluate an objective:

1. **`ess.samplers` / `ess.baseline` (upstream permanent home for objective-free geometry):**
   Purely geometric, quasi-random, or space-filling generators on $[0, 1]^D$ that **never** call
   an objective function ($1N$ budget): `UniformSampler`, `HLCSampler`, `MaximinLHSSampler`
   (Morris-Mitchell $\phi_q$ coordinate exchange), `SobolSampler` (with Matoušek `scramble='lms'`
   linear matrix scrambling + digital shift), `ChaoticSampler`, and `CVTSampler` (high-$D$
   sampling-based Monte-Carlo Lloyd CVT). Until consolidated upstream in `ess` (`mariolpantunes/ess#9`),
   they live in `pyBlindOpt.utils`.
2. **`pyBlindOpt.utils` (`Sampler` hierarchy):** Objective-free `sample(n_pop, bounds) -> (n_pop, D)`
   samplers (and future thin adapters over `ess.samplers`).
3. **`pyBlindOpt.init` (objective-aware initializers):** Any method that evaluates `objective`
   (strictly in `n_pop`-row batches) and selects `n_pop` survivors from a $kN$ pool ($k \ge 2$):
   `opposition_based` (OBL), `quasi_opposition_based` (QOBL), `quasi_reflected_opposition_based`
   (QROBL), `generalized_opposition_based` (GOBL), `centroid_opposition_based` (COBL),
   `round_init`, and `oblesa` (all OBL helpers accept `n_rounds >= 1` for budget-matched $2kN$ pools).

---

## 2. `pyBlindOpt.init.oblesa` API Specification

```python
oblesa(
    objective: Callable,
    bounds: np.ndarray,
    *,
    population: np.ndarray | utils.Sampler | None = None,
    n_pop: int = 30,
    selection: str = "best",
    opp: str = "quasi",
    opp_ess: bool = False,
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
    engine: Callable | None = None,
    diversity_weight: float = 0.25,
) -> np.ndarray
```

### Pipeline & Budget Contract
1. Draw base sample $P_0$ of size `n_pop` (or validate supplied `population`).
2. If `opp != 'none'`, generate opposite block $P_{\text{obl}}$ (`'standard'` or `'quasi'`),
   and evaluate each `n_pop`-sized block separately.
3. Repeat `rounds` times (when `n_ess > 0`):
   - Call `engine(A, bounds, n=n_ess, seed=rng, **forwarded)` on the accumulated anchor pool $A$.
   - Optionally oppose the probe block (`opp_ess=True` and `opp != 'none'`).
   - Evaluate the probe block in exact `n_pop`-sized batches and append to $A$.
4. Select `n_pop` rows via `utils.select_indices(..., selection=selection, diversity_weight=diversity_weight)`.
5. Total evaluations are deterministic up front via `oblesa_pool_size(n_pop, n_ess=..., rounds=..., opp=..., opp_ess=...)`.

### Validation & ESS >= 0.8.4 Mapping
- `opp in {'none', 'standard', 'quasi', 'quasi_reflected', 'centroid', 'generalized'}`,
  `rounds >= 1`, `0 <= diversity_weight <= 1`, `force_weight >= 0`, `k_cand >= 1`,
  `n_pop >= 1`, `n_ess >= 0`.
- `(n_ess * (2 if opp_ess and opp != 'none' else 1)) % n_pop == 0`.
- On `EmptySpaceSearch >= 0.8.4` (composed static anchor fields + always-on fitness terrain),
  `opp_ess=True` (doubling ESS probes via opposition) is kept as a legacy/ablation option;
  clean non-doubled budgets (`opp_ess=False` with `rounds >= 2` or `n_ess = 2 * n_pop`) are the
  preferred 4N/3N configurations.
- Default engine (`_ess_engine`) strips fixed (`bounds[:, 0] == bounds[:, 1]`) dimensions before
  calling `ess.esa` and forwards:
  - `scores` -> `fitness` (lower = better; non-finite entries replaced by worst finite score,
    or `None` if all non-finite).
  - `force_weight` -> `fitness_weight`, `k_cand` -> `init_pool`, plus `p`, `search_mode`,
    `radius`, `radius_target`.
- Custom engines declare accepted extra kwargs via `engine.accepts: frozenset[str]`.

---

## 3. Callback API Specification (`pyBlindOpt.callback` & `Optimizer`)

### 3.1 Callback Callable & `CallbackResult`
```python
Trigger = Callable[[int, np.ndarray, np.ndarray], bool]
Callback = Callable[[int, np.ndarray, np.ndarray], bool | np.ndarray | CallbackResult | None]

@dataclass(frozen=True)
class CallbackResult:
    stop: bool = False
    population: np.ndarray | None = None
    accept: Literal["always", "better"] = "always"
    full_batch: bool = False
```

- `None` / `False`: no-op; `True`: abort loop.
- `np.ndarray`: legacy shorthand for `CallbackResult(population=arr, accept="always", full_batch=False)`.
- `accept="better"`: `Optimizer._process_callbacks` commits only changed rows whose evaluated
  score strictly improves on the previous score (or replaces a non-finite score), preventing
  poor probes from poisoning difference-vector optimizers (JADE/SHADE) at zero extra evals.
- `full_batch=True`: `Optimizer._process_callbacks` evaluates the full `n_pop` population
  instead of `self.pop[changed_mask]`, preserving the strict `n_pop` batch invariant for
  live neuro-evolution objectives.

### 3.2 Composable Triggers
- `PeriodicTrigger(interval=10, *, warmup=0)`
- `ProbabilisticTrigger(probability=0.1, *, warmup=1, cooldown=0, seed=None)`
- `StagnationTrigger(patience=10, *, min_delta=1e-6, warmup=1, cooldown=5)`
- Any user/algorithm heuristic callable `(epoch, fitness, population) -> bool` is accepted.

### 3.3 `pyBlindOpt.callback.EmptySpaceMutation`

```python
EmptySpaceMutation(
    bounds: np.ndarray,
    *,
    fraction: float = 0.2,
    trigger: Trigger | None = None,
    scope: Literal["global", "envelope", "adaptive"] = "envelope",
    envelope_pad: float = 0.25,
    accept: Literal["always", "better"] = "better",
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
)
```

- **Decoupled Trigger:** Defaults to `StagnationTrigger(patience=10, min_delta=1e-6, warmup=1, cooldown=5)`.
- **Placement Scope (`scope`):**
  - `'global'`: full domain `bounds`.
  - `'envelope'` (default): expanded bounding box (`envelope_pad * span`, default `0.25`) around
    the current population in free search coordinates, keeping probes compatible with contracting
    optimizers and unlocking stalled local/swarm searches.
  - `'adaptive'`: stays in `'envelope'` until 2 consecutive envelope events fail to improve the
    best score, then performs one `'global'` escape event and resets.
- **Amortized Archive & Shared Stratified Anchor Sampler (`utils.select_anchors`):** Same
  $O(1)$-amortized doubling buffer and two-stage hybrid anchor sampler (`elite_ratio=0.5`
  thinned elites + toroidal $L^p$ FPS coverage), shared with `oblesa` when `anchors` is set.

### 3.4 Other Built-in Callbacks
- `EarlyStopping(threshold=0.0) -> bool`: stops when the best non-NaN score is `< threshold` (or all scores are NaN), without `warnings` context overhead.
- `PatienceStopping(patience=10, min_delta=1e-6, percentage=False) -> bool`: validates `patience >= 1` and `min_delta >= 0.0`, guards `percentage=True` on non-finite `best_score`, and treats all-NaN epochs as stagnation.
- `CountEpochs() -> None`: records executed epochs (`epoch + 1`).
- `ClampBounds(bounds, *, trigger=None, full_batch=False) -> CallbackResult | None`: validates `(d, 2)` bounds, fast-paths `None` (zero allocation) when all rows are already feasible, and returns `CallbackResult(population=clipped, accept="always", full_batch=self.full_batch)` when clamping occurs.

---

## 4. Measured Performance & Empirical Baselines (`ESS 0.8.2` + `torann 0.8.1`)

### Wall-Clock Profile (single core, local CPU)
- `ess.esa(N0=60, n=30)` on Rastrigin:
  - `d=10`: `45.9 ms` (`setup=12.7ms`, `force=6.0ms`, `guide=4.3ms`, `query=3.5ms`, `replace=1.8ms`, `trust=0.67`)
  - `d=30`: `28.3 ms` (`setup=13.0ms`, `force=5.6ms`, `guide=1.9ms`, `query=1.6ms`, `replace=2.3ms`, `trust=0.34`)
  - `d=64`: `61.8 ms` (`setup=24.9ms`, `force=14.8ms`, `guide=6.5ms`, `query=3.9ms`, `replace=2.6ms`, `trust=0.27`)
  - `d=100`: `72.2 ms` (`setup=32.8ms`, `force=15.6ms`, `guide=5.7ms`, `query=4.3ms`, `replace=2.6ms`, `trust=0.48`)
- `EmptySpaceMutation` at `d=30, anchors=120`:
  - Archive `N=500`: `archive=0.7ms`, `sample_anchors=7.7ms`, `full_candidates=24.7ms` (`trust=0.48`)
  - Archive `N=2000`: `archive=2.4ms`, `sample_anchors=15.2ms`, `full_candidates=38.4ms` (`trust=0.58`)
  - Archive `N=5000`: `archive=6.1ms`, `sample_anchors=16.8ms`, `full_candidates=34.4ms` (`trust=0.44`)

### Empirical Summary (Slurm Factorial Sweeps, 10 functions, off-center shifted optima)
- **OBLESA factorial (`results/oblesa-fact`, job `21181`, 37,000 runs, 1,000 cells across `hc/aca/pso/gwo/jade`, `d in {10, 30, 64, 100}`):**
  - Every `opp_ess=True` arm beats `qobl` (rank `16.61–17.46` vs `qobl` `17.50`, `random4x` `22.98`, `random` `25.09`, `lhs` `25.23`, `sobol` `25.69`).
  - Best overall arm: `ob_oe1_w0.25_dw0.1_p1_r1` (rank `16.61`, `547W/416L` = `56.8%` vs `qobl`, median ratio `0.9804`).
- **`EmptySpaceMutation` factorial (`results/mut-fact`, job `21182`, 12,750 runs, 750 cells across `aca/pso/gwo/jade/shade`, `d in {10, 30, 64}`):**
  - Old probabilistic (`prob_old_global`): `239W/507L/4T` (`32.0%` active win rate, median active ratio `1.1452x` worse).
  - Stagnation + `accept='always'` (`sc_adapt_acc_always_f0.2`): `138W/266L/346T` (`34.2%` active win rate, `1.0235x`).
  - Stagnation + `accept='better'`: eliminates regression across all optimizers and flips net-positive: `sc_adapt_acc_better_f0.2` (`23W/22L`, `51.1%`), `sc_envel_acc_better_f0.2` (`34W/22L`, `60.7%`), `sc_adapt_acc_better_e0.3` (`22W/14L`, `61.1%`), and `sc_adapt_acc_better_p0.5` (`26W/14L`, `65.0%`), all with median active ratio `1.0000`.

---

## 5. Identified Bottlenecks & Open Issues

| # | Category | Issue / Bottleneck | Status / Next Action |
|---|---|---|---|
| 1 | **Contract** | `Optimizer._process_callbacks` evaluates `self.pop[changed_mask]` (`m < n_pop`), breaking strict `n_pop` batch neuro-evolution servers when `EmptySpaceMutation` or `ClampBounds` fires with partial rows. | **Resolved** via `CallbackResult(full_batch=True)` in `Optimizer._process_callbacks`, `EmptySpaceMutation`, and `ClampBounds`. |
| 2 | **Algorithm** | Global-box ESS probes injected distant outliers into contracting difference-vector optimizers (JADE/SHADE). | **Resolved** via `scope='envelope'|'adaptive'` and default `accept='better'` (verified in `mut-fact`: flips active win rate from `32.0%` to `51.1–65.0%` with `1.0000` median active ratio). |
| 3 | **Algorithm** | In ESS 0.8.2, `fitness_weight` saturates above `1 / trust` for uphill damping and above `PLACEMENT_WEIGHT_CAP = 0.5` during placement. | **Measured** in `oblesa-fact` (job `21181`): `opp_ess=True` with `force_weight=0.25–0.5, diversity_weight=0.0–0.1` achieves top rank (`16.61`, `56.8%` vs `qobl`). |
| 4 | **Performance** | `ess.esa` `setup_s` (~45% of wall time at `d=100`, `32.8 ms`) and `force_s` (~22%, `15.6 ms`) dominate `oblesa` wall time, and multi-round `oblesa` pays this serially per round. | Upstream ESS/torann optimization (index reuse across rounds or faster `InverseDistance` LOO fit); within `pyBlindOpt`, `k_cand=64` already avoids the 4.5–7x cost of large pools. |
| 5 | **Performance** | `_sample_anchors` toroidal FPS takes `~15–17 ms` at `N=2000..5000, d=30, anchors=120`. | Bounded by the `max(1024, 8 * m)` candidate cap and `p == 1.0` power-skip fast path; further speedup requires incremental anchor maintenance or compiled toroidal FPS. |
| 6 | **Edge Case** | `oblesa` forwards `bounds` directly to `ess.esa`, which failed on zero-width (fixed) dimensions (`bounds[:, 0] == bounds[:, 1]`), unlike `EmptySpaceMutation` which strips fixed dims. | **Resolved** in `_ess_engine` (strips and restores fixed dimensions) and `ess >= 0.8.4`. |
