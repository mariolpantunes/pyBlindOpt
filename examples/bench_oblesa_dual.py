"""Slurm sweep: Dual-Scope (Local -> Global) OBLESA vs Global-Only OBLESA & SOTA baselines.

Benchmarks 36 paired arms (1N/2N/3N/4N baselines, uniform nulls, global-only
OBLESA, local-only OBLESA, and 16 dual-scope Local -> Global OBLESA variants)
across 7 optimizers, 7 shifted landscapes, d in {10, 30, 64, 100, 200}, and 5 seeds.

Usage:
    python examples/bench_oblesa_dual.py --out results/oblesa-dual-084 -j 16
"""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing
import os
import resource
import time

import numpy as np

import pyBlindOpt.aca as aca
import pyBlindOpt.de as de
import pyBlindOpt.functions as functions
import pyBlindOpt.ga as ga
import pyBlindOpt.gwo as gwo
import pyBlindOpt.hc as hc
import pyBlindOpt.init as init
import pyBlindOpt.pso as pso
import pyBlindOpt.utils as utils

LANDSCAPES = [
    "sphere",
    "ellipsoid",
    "sparse_axis",
    "rosenbrock",
    "rastrigin",
    "schwefel",
    "ackley",
]

ARM_BUDGETS: dict[str, int] = {
    "random": 1,
    "lhs": 1,
    "maximin_lhs": 1,
    "sobol_lms": 1,
    "cvt": 1,
    "obl": 2,
    "qobl": 2,
    "qrobl": 2,
    "gobl": 2,
    "cobl": 2,
    "rand_3n": 3,
    "rand_4n": 4,
    "qobl_2r": 4,
    "ob_null_glob_r2": 4,
    "ob_glob_r1": 3,
    "ob_glob_r2": 4,
    "ob_glob_r2_mlhs": 4,
    "ob_null_dual_f10": 4,
    "ob_null_dual_f05": 4,
    "ob_dual_f10_p00": 4,
    "ob_dual_f10_p10": 4,
    "ob_dual_f05_p00": 4,
    "ob_dual_f05_p10": 4,
    "ob_dual_f025_p00": 4,
    "ob_dual_f10_best00": 4,
    "ob_dual_f05_best00": 4,
    "ob_dual_f10_maximin25": 4,
    "ob_dual_f05_maximin25": 4,
    "ob_dual_f10_prob25": 4,
    "ob_dual_f10_mlhs": 4,
    "ob_dual_f05_mlhs": 4,
    "ob_dual_f10_sobol": 4,
    "ob_dual_f05_fw00": 4,
    "ob_dual_r2_f10": 6,
    "ob_dual_r2_f05": 6,
    "ob_loc_r1_f05": 3,
}


def _make_objective(name: str, dim: int, shift: np.ndarray):
    if name == "ellipsoid":
        weights = np.geomspace(1.0, 1e4, dim)
        return lambda x: np.sum(weights * (np.atleast_2d(x) - shift) ** 2, axis=1)
    if name == "sparse_axis":
        k_active = max(1, dim // 5)
        weights = np.ones(dim)
        weights[:k_active] = 100.0
        weights[k_active:] = 0.01
        return lambda x: np.sum(weights * (np.atleast_2d(x) - shift) ** 2, axis=1)
    base_fn = getattr(functions, name)
    return lambda x: base_fn(np.atleast_2d(x) - shift)


def _rand_kn(f, bounds: np.ndarray, n_pop: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pool = utils.RandomSampler(rng).sample(k * n_pop, bounds)
    scores = np.concatenate([f(pool[i : i + n_pop]) for i in range(0, k * n_pop, n_pop)])
    idx = utils.select_indices(pool, scores, n_pop, selection="best", diversity_weight=0.0, rng=rng)
    return pool[idx]


def _run_optimizer(opt_name: str, objective, bounds: np.ndarray, pop: np.ndarray, n_pop: int, n_iter: int, seed: int) -> float:
    p_copy = pop.copy()
    if opt_name == "hc":
        _, best = hc.hill_climbing(objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter, step_size=0.2, seed=seed)
    elif opt_name == "ga":
        _, best = ga.genetic_algorithm(objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter, seed=seed)
    elif opt_name == "pso":
        _, best = pso.particle_swarm_optimization(objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter, seed=seed)
    elif opt_name == "gwo":
        _, best = gwo.grey_wolf_optimization(objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter, seed=seed)
    elif opt_name == "de":
        _, best = de.differential_evolution(objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter, variant="best/1/bin", seed=seed)
    elif opt_name == "aca":
        _, best = aca.andean_condor_algorithm(objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter, seed=seed)
    elif opt_name == "jade":
        _, best = de.differential_evolution(
            objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter,
            variant="current-to-pbest/1/bin", parent_selection="tournament", policy="jade", p=0.1, seed=seed,
        )
    else:
        raise ValueError(f"Unknown optimizer {opt_name!r}")
    return float(best)


def _build_pops(f, bounds: np.ndarray, n_pop: int, seed: int) -> tuple[dict[str, np.ndarray], dict[str, int], dict[str, float]]:
    evals = [0]

    def _counted(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(x)
        evals[0] += arr.shape[0]
        return f(arr)

    def _rng() -> np.random.Generator:
        return np.random.default_rng(seed)

    def _ob(**kw):
        return init.oblesa(_counted, bounds, n_pop=n_pop, seed=seed, **kw)

    specs: list[tuple[str, object]] = [
        ("random", lambda: utils.RandomSampler(_rng()).sample(n_pop, bounds)),
        ("lhs", lambda: utils.HLCSampler(_rng()).sample(n_pop, bounds)),
        ("maximin_lhs", lambda: utils.MaximinLHSSampler(_rng()).sample(n_pop, bounds)),
        ("sobol_lms", lambda: utils.SobolSampler(_rng(), scramble="lms").sample(n_pop, bounds)),
        ("cvt", lambda: utils.CVTSampler(_rng()).sample(n_pop, bounds)),
        ("obl", lambda: init.opposition_based(_counted, bounds, n_pop=n_pop, seed=seed)),
        ("qobl", lambda: init.quasi_opposition_based(_counted, bounds, n_pop=n_pop, seed=seed)),
        ("qrobl", lambda: init.quasi_reflected_opposition_based(_counted, bounds, n_pop=n_pop, seed=seed)),
        ("gobl", lambda: init.generalized_opposition_based(_counted, bounds, n_pop=n_pop, seed=seed)),
        ("cobl", lambda: init.centroid_opposition_based(_counted, bounds, n_pop=n_pop, seed=seed)),
        ("rand_3n", lambda: _rand_kn(_counted, bounds, n_pop, 3, seed)),
        ("rand_4n", lambda: _rand_kn(_counted, bounds, n_pop, 4, seed)),
        ("qobl_2r", lambda: init.quasi_opposition_based(_counted, bounds, n_pop=n_pop, seed=seed, n_rounds=2)),
        ("ob_null_glob_r2", lambda: _ob(scope="global", rounds=2, engine=init.uniform_engine, selection="best", diversity_weight=0.25)),
        ("ob_glob_r1", lambda: _ob(scope="global", rounds=1, selection="best", diversity_weight=0.25)),
        ("ob_glob_r2", lambda: _ob(scope="global", rounds=2, selection="best", diversity_weight=0.25)),
        ("ob_glob_r2_mlhs", lambda: _ob(population=utils.MaximinLHSSampler(_rng()), scope="global", rounds=2, selection="best", diversity_weight=0.25)),
        ("ob_null_dual_f10", lambda: _ob(scope="dual", rounds=1, local_fraction=1.0, envelope_pad=0.0, engine=init.uniform_engine, selection="best", diversity_weight=0.25)),
        ("ob_null_dual_f05", lambda: _ob(scope="dual", rounds=1, local_fraction=0.5, envelope_pad=0.0, engine=init.uniform_engine, selection="best", diversity_weight=0.25)),
        ("ob_dual_f10_p00", lambda: _ob(scope="dual", rounds=1, local_fraction=1.0, envelope_pad=0.0, selection="best", diversity_weight=0.25)),
        ("ob_dual_f10_p10", lambda: _ob(scope="dual", rounds=1, local_fraction=1.0, envelope_pad=0.1, selection="best", diversity_weight=0.25)),
        ("ob_dual_f05_p00", lambda: _ob(scope="dual", rounds=1, local_fraction=0.5, envelope_pad=0.0, selection="best", diversity_weight=0.25)),
        ("ob_dual_f05_p10", lambda: _ob(scope="dual", rounds=1, local_fraction=0.5, envelope_pad=0.1, selection="best", diversity_weight=0.25)),
        ("ob_dual_f025_p00", lambda: _ob(scope="dual", rounds=1, local_fraction=0.25, envelope_pad=0.0, selection="best", diversity_weight=0.25)),
        ("ob_dual_f10_best00", lambda: _ob(scope="dual", rounds=1, local_fraction=1.0, envelope_pad=0.0, selection="best", diversity_weight=0.0)),
        ("ob_dual_f05_best00", lambda: _ob(scope="dual", rounds=1, local_fraction=0.5, envelope_pad=0.0, selection="best", diversity_weight=0.0)),
        ("ob_dual_f10_maximin25", lambda: _ob(scope="dual", rounds=1, local_fraction=1.0, envelope_pad=0.0, selection="maximin", diversity_weight=0.25)),
        ("ob_dual_f05_maximin25", lambda: _ob(scope="dual", rounds=1, local_fraction=0.5, envelope_pad=0.0, selection="maximin", diversity_weight=0.25)),
        ("ob_dual_f10_prob25", lambda: _ob(scope="dual", rounds=1, local_fraction=1.0, envelope_pad=0.0, selection="prob", diversity_weight=0.25)),
        ("ob_dual_f10_mlhs", lambda: _ob(population=utils.MaximinLHSSampler(_rng()), scope="dual", rounds=1, local_fraction=1.0, envelope_pad=0.0, selection="best", diversity_weight=0.25)),
        ("ob_dual_f05_mlhs", lambda: _ob(population=utils.MaximinLHSSampler(_rng()), scope="dual", rounds=1, local_fraction=0.5, envelope_pad=0.0, selection="best", diversity_weight=0.25)),
        ("ob_dual_f10_sobol", lambda: _ob(population=utils.SobolSampler(_rng(), scramble="lms"), scope="dual", rounds=1, local_fraction=1.0, envelope_pad=0.0, selection="best", diversity_weight=0.25)),
        ("ob_dual_f05_fw00", lambda: _ob(scope="dual", rounds=1, local_fraction=0.5, envelope_pad=0.0, force_weight=0.0, selection="best", diversity_weight=0.25)),
        ("ob_dual_r2_f10", lambda: _ob(scope="dual", rounds=2, local_fraction=1.0, envelope_pad=0.0, selection="best", diversity_weight=0.25)),
        ("ob_dual_r2_f05", lambda: _ob(scope="dual", rounds=2, local_fraction=0.5, envelope_pad=0.0, selection="best", diversity_weight=0.25)),
        ("ob_loc_r1_f05", lambda: _ob(scope="local", rounds=1, local_fraction=0.5, envelope_pad=0.0, selection="best", diversity_weight=0.25)),
    ]
    pops: dict[str, np.ndarray] = {}
    init_evals: dict[str, int] = {}
    init_ms: dict[str, float] = {}
    for name, fn in specs:
        evals[0] = 0
        t0 = time.perf_counter()
        pops[name] = fn()  # type: ignore[operator]
        init_ms[name] = round((time.perf_counter() - t0) * 1000.0, 2)
        init_evals[name] = evals[0] if evals[0] > 0 else n_pop
    return pops, init_evals, init_ms


def _run_cell(task: tuple[str, int, int, list[str], int, int]) -> list[dict]:
    fn_name, dim, seed, opts, n_pop, n_iter = task
    bounds = np.tile([-5.0, 5.0], (dim, 1))
    shift = np.random.default_rng(60000 + dim * 100 + seed).uniform(-4.0, 4.0, size=dim)
    f = _make_objective(fn_name, dim, shift)
    pops, init_evals, init_ms = _build_pops(f, bounds, n_pop, seed)
    init_bests = {k: float(np.min(f(p))) for k, p in pops.items()}

    rows: list[dict] = []
    for opt_name in opts:
        for arm_name, budget_mult in ARM_BUDGETS.items():
            t0 = time.perf_counter()
            best = _run_optimizer(opt_name, f, bounds, pops[arm_name], n_pop, n_iter, seed + 500)
            rows.append({
                "optimizer": opt_name,
                "function": fn_name,
                "dim": dim,
                "seed": seed,
                "arm": arm_name,
                "budget_mult": budget_mult,
                "init_evals": init_evals[arm_name],
                "init_best": init_bests[arm_name],
                "final_best": best,
                "init_ms": init_ms[arm_name],
                "opt_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
    return rows


def _midranks(vals: np.ndarray) -> np.ndarray:
    order = np.argsort(vals)
    ranks = np.empty(len(vals), dtype=float)
    i = 0
    while i < len(vals):
        j = i
        tol = 1e-9 * max(1.0, abs(vals[order[i]]))
        while j + 1 < len(vals) and abs(vals[order[j + 1]] - vals[order[i]]) <= tol:
            j += 1
        mr = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = mr
        i = j + 1
    return ranks


def _format_block(title: str, cells: list[dict[str, dict]], arms: list[str], ref: str) -> list[str]:
    n_cells = len(cells)
    rank_sum = dict.fromkeys(arms, 0.0)
    w_ref, l_ref = dict.fromkeys(arms, 0), dict.fromkeys(arms, 0)
    ratios: dict[str, list[float]] = {a: [] for a in arms}
    init_times: dict[str, list[float]] = {a: [] for a in arms}

    for m in cells:
        ranks = _midranks(np.array([m[a]["final_best"] for a in arms]))
        b0 = m[ref]["final_best"]
        for i, a in enumerate(arms):
            rank_sum[a] += ranks[i]
            v = m[a]["final_best"]
            tol = 1e-9 * max(1.0, abs(v), abs(b0))
            if v < b0 - tol:
                w_ref[a] += 1
            elif v > b0 + tol:
                l_ref[a] += 1
            ratios[a].append((v + 1e-12) / (b0 + 1e-12))
            init_times[a].append(m[a]["init_ms"])

    lines = [f"=== {title} ({n_cells} cells, ref={ref}) ==="]
    for pos, a in enumerate(sorted(arms, key=lambda x: rank_sum[x]), 1):
        w, lo = w_ref[a], l_ref[a]
        wp = 100.0 * w / max(1, w + lo)
        lines.append(
            f"  #{pos:2d} {a:22s} | b={ARM_BUDGETS[a]}N | rank={rank_sum[a]/n_cells:5.2f} "
            f"| vs_{ref}={w:4d}W/{lo:4d}L ({wp:5.1f}%) "
            f"| med_ratio={float(np.median(ratios[a])):.4f} | med_ms={float(np.median(init_times[a])):6.2f}"
        )
    return lines


def _write_summary(rows: list[dict], out_path: str) -> None:
    cells_map: dict[tuple[str, str, int, int], dict[str, dict]] = collections.defaultdict(dict)
    for r in rows:
        cells_map[(r["optimizer"], r["function"], r["dim"], r["seed"])][r["arm"]] = r
    cells = list(cells_map.values())
    all_arms = list(ARM_BUDGETS)
    lines = _format_block("OVERALL LEADERBOARD", cells, all_arms, "random")
    for b_mult, ref in ((1, "random"), (2, "qobl"), (3, "ob_glob_r1"), (4, "qobl_2r")):
        sub_arms = [a for a, bm in ARM_BUDGETS.items() if bm == b_mult]
        lines.append("")
        lines.extend(_format_block(f"BUDGET {b_mult}N", cells, sub_arms, ref))
    for d in sorted({r["dim"] for r in rows}):
        d_cells = [m for k, m in cells_map.items() if k[2] == d]
        lines.append("")
        lines.extend(_format_block(f"DIM={d}", d_cells, all_arms, "qobl"))
    text = "\n".join(lines) + "\n"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("-j", "--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t_start = time.perf_counter()
    funcs = LANDSCAPES[:2] if args.smoke else LANDSCAPES
    dims = [10] if args.smoke else [10, 30, 64, 100, 200]
    seeds = [0] if args.smoke else list(range(5))
    opts = ["hc", "de"] if args.smoke else ["hc", "ga", "pso", "gwo", "de", "aca", "jade"]
    n_pop, n_iter = (12, 20) if args.smoke else (30, 500)

    tasks = [(fn, d, s, opts, n_pop, n_iter) for fn in funcs for d in dims for s in seeds]
    print(f"Running {len(tasks)} oblesa-dual cells ({len(ARM_BUDGETS)} arms x {len(opts)} opts) on {args.jobs} workers...", flush=True)
    with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
        nested = pool.map(_run_cell, tasks, chunksize=max(1, len(tasks) // (args.jobs * 4)))
    rows = [r for batch in nested for r in batch]

    with open(os.path.join(args.out, "results.jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    _write_summary(rows, os.path.join(args.out, "summary.txt"))
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"Done {len(rows)} rows in {time.perf_counter() - t_start:.1f}s (peak RSS {rss_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
