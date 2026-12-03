# pyBlindOpt Specification — Evaluation Contract, OBLESA & EmptySpaceMutation

This document defines the public contracts and APIs for:
1. The **fixed `n_pop` batch evaluation invariant** (required by live neuro-evolution demos).
2. **`pyBlindOpt.init.oblesa`** (aligned with `EmptySpaceSearch >= 0.8.2` and `torann >= 0.8.1`).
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
- **Initializers:** `opposition_based`, `quasi_opposition_based`, and `oblesa` slice every
  objective evaluation into exact `n_pop`-row chunks. `oblesa` rejects any `(n_ess, opp_ess)`
  combination whose probe block is not a multiple of `n_pop` up front (`ValueError`).
- **Documented Exceptions (explicitly declared, not regressions):**
  - `cuckoo_search` (`cs`): its abandonment step evaluates only the abandoned subset
    (`pa * n_pop` rows); padding to `n_pop` would waste ~60% of evaluations.
  - `differential_evolution(policy='lshade')`: linear population reduction shrinks the batch
    size over epochs down to 4. Use `policy='shade'` when a fixed `n_pop` batch is required.
  - `Optimizer._process_callbacks` with partial-population mutations (such as
    `EmptySpaceMutation` with `fraction < 1.0`): re-evaluates only the `m < n_pop` modified
    rows (see Issue 1 below).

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

### Validation & ESS 0.8.2 Mapping
- `opp in {'none', 'standard', 'quasi'}`, `rounds >= 1`, `0 <= diversity_weight <= 1`,
  `force_weight >= 0`, `k_cand >= 1`, `n_pop >= 1`, `n_ess >= 0`.
- `(n_ess * (2 if opp_ess and opp != 'none' else 1)) % n_pop == 0`.
- Default engine (`_ess_engine`) forwards to `ess.esa`:
  - `scores` -> `fitness` (lower = better; non-finite entries replaced by worst finite score,
    or `None` if all non-finite).
  - `force_weight` -> `fitness_weight`, `k_cand` -> `init_pool`, plus `p`, `search_mode`,
    `radius`, `radius_target`.
- Custom engines declare accepted extra kwargs via `engine.accepts: frozenset[str]`.

---

## 3. `pyBlindOpt.callback.EmptySpaceMutation` API Specification

```python
EmptySpaceMutation(
    bounds: np.ndarray,
    *,
    fraction: float = 0.2,
    trigger: Literal["stagnation", "probabilistic"] = "stagnation",
    patience: int = 10,
    min_delta: float = 1e-6,
    cooldown: int = 5,
    probability: float = 0.1,
    warmup: int = 1,
    fitness_weight: float = 1.0,
    adaptive_weight: bool = True,
    anchors: int | None = None,
    elite_ratio: float = 0.3,
    log_dims: np.ndarray | None = None,
    p: float = 1.0,
    search_mode: str = "auto",
    radius: float | None = None,
    radius_target: int | None = None,
    k_cand: int = 64,
    seed: int | np.random.Generator | None = None,
)
```

### Contract & Behaviour
- **Callback signature:** `__call__(epoch, fitness, population) -> np.ndarray | None`.
  Returns `None` when inactive, or a copied population with the `m = min(max(1, round(fraction * n_pop)), n_pop - 1)`
  worst members replaced (non-finite scores sort worst and are replaced first; best member is never replaced).
- **Amortized Archive:** Stores every unique evaluated row in an $O(1)$-amortized doubling
  buffer (`archive_x`, `archive_f`), deduplicated by row bytes, in free search coordinates
  (fixed dimensions where `lo == hi` are stripped before ESS and restored afterwards;
  `log_dims` are transformed via `log`/`exp`).
- **Stratified High-Dimensional Anchor Sampler (`_sample_anchors`):**
  - Effective anchor budget $m = \text{anchors}$ if set, else $\min(N, \max(64, \min(256, 4 D_{\text{free}})))$.
  - **Stage 1 (Fitness-field anchors, `elite_ratio` of $m$):** Starts at `argmin(scores)`
    and runs toroidal $L^p$ farthest-point thinning inside the top-ranked fitness pool
    (`argpartition`), preserving well-spaced support for ESS's `InverseDistance` terrain
    without packing converged duplicates.
  - **Stage 2 (Coverage / repulsion anchors, remainder of $m$):** Toroidal $L^p$
    farthest-point sampling over the rest of the archive (capped at `max(1024, 8 * m)`
    candidates when $N$ is large so cost stays bounded), preventing converged clusters
    from over-saturating repulsion.
- **Generic Optimization-Trajectory Awareness:**
  - Tracks `stagnation` (epochs without best-score improvement beyond `min_delta * max(1, |best|)`)
    and `pop_spread` (mean normalized per-dimension standard deviation in search space).
  - `trigger='stagnation'` (default) fires only when `stagnation >= patience` and `cooldown`
    epochs have elapsed since the last event — avoiding disruption to converging optimizers
    such as JADE/SHADE. `trigger='probabilistic'` fires with `probability` per epoch.
  - `adaptive_weight=True` scales `fitness_weight` by `min(1.0, pop_spread / 0.05)` so a
    tightly collapsed population escapes its local trap instead of being pulled back into it.
- **Telemetry:** Exposes `events`, `replaced`, `stagnation`, `pop_spread`, and `last_stats`
  (ESS 0.8.2 `stats` dictionary: `field_trust`, `k_att`, `epochs_total`, timing buckets).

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

### Empirical Summary (smoke benchmarks, 8 functions, shifted optima)
- **OBLESA (`rounds=1`) vs baselines (`n_pop=30, n_iter=60`, 40 runs/dim):**
  - Consistently beats `random`, `random3x`, and `obl` across `d in {10, 30, 64}` on DE(JADE), PSO, and GWO.
  - Beats `qobl` on median final score at `d=64` on JADE (`84.7` vs `98.7`) and PSO (`111.2` vs `126.1`),
    and at `d=30` on GWO (`18.4` vs `25.8`), while tying or trailing `qobl` on `d=10/30` JADE where
    `qobl` concentrates near the center-shifted optima.
- **`EmptySpaceMutation` (80 paired runs/optimizer, `d in {10, 30}`, `n_pop=30, n_iter=150`):**
  - Old probabilistic (`probability=0.1`, pure FPS): broke JADE (`10W/70L`, median ratio `2.96x` worse)
    and SHADE (`7W/73L`, `2.79x` worse).
  - New stagnation-aware (`trigger='stagnation'`, hybrid anchors, adaptive weight): cuts median
    degradation on JADE/SHADE from `~2.9x` down to `1.017x` / `1.001x` (nearly neutral, `34–35` ties)
    and is net-positive on GA (`3W/2L/75T`).

---

## 5. Identified Bottlenecks & Open Issues

| # | Category | Issue / Bottleneck | Status / Next Action |
|---|---|---|---|
| 1 | **Contract** | `Optimizer._process_callbacks` evaluates `self.pop[changed_mask]` (`m < n_pop`), breaking strict `n_pop` batch neuro-evolution servers when `EmptySpaceMutation` fires with `fraction < 1.0`. | Documented as a partial-batch exception (like `cs`). Fix by adding an optional `strict_batch` / full-population callback evaluation mode in `Optimizer` when neuro-evolution demos use partial-row callbacks. |
| 2 | **Algorithm** | Global-box ESS probes still inject distant outliers into contracting difference-vector optimizers (JADE/SHADE) when stagnation fires (`6W/40L` on JADE, though median ratio is `1.017x`). | Investigate an optional **envelope-scoped search box** (expanded bounding box around the current population) when `pop_spread` is contracting, keeping global-box placement for full-collapse escapes. |
| 3 | **Algorithm** | In ESS 0.8.2, `fitness_weight` saturates above `1 / trust` for uphill damping and above `PLACEMENT_WEIGHT_CAP = 0.5` during placement (`force_weight=1.0` and `4.0` were identical at `d=64`). | Re-run the Slurm `bench_init_oblesa.py` sweep over `force_weight in [0.0, 0.25, 0.5, 1.0, 2.0]`, `p in [0.5, 0.75, 1.0]`, `rounds in [1, 2, 3]`, and `opp_ess in [False, True]` to re-tune ESS 0.8.2 defaults. |
| 4 | **Performance** | `ess.esa` `setup_s` (~45% of wall time at `d=100`, `32.8 ms`) and `force_s` (~22%, `15.6 ms`) dominate `oblesa` wall time, and multi-round `oblesa` pays this serially per round. | Upstream ESS/torann optimization (index reuse across rounds or faster `InverseDistance` LOO fit); within `pyBlindOpt`, `k_cand=64` already avoids the 4.5–7x cost of large pools. |
| 5 | **Performance** | `_sample_anchors` toroidal FPS takes `~15–17 ms` at `N=2000..5000, d=30, anchors=120`. | Bounded by the `max(1024, 8 * m)` candidate cap and `p == 1.0` power-skip fast path; further speedup requires incremental anchor maintenance or compiled toroidal FPS. |
| 6 | **Edge Case** | `oblesa` forwards `bounds` directly to `ess.esa`, which fails on zero-width (fixed) dimensions (`bounds[:, 0] == bounds[:, 1]`), unlike `EmptySpaceMutation` which strips fixed dims. | Strip and restore fixed dimensions in `_ess_engine` if fixed-parameter domains are needed in `oblesa`. |
