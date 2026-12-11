"""Slurm sweep 3: EmptySpaceMutation across all 12 initializers (ESS >= 0.8.4).

Benchmarks 24 paired arms (12 initializers with and without EmptySpaceMutation)
across 7 optimizers, 7 shifted landscapes, d in {10, 30, 64, 100, 200}, and 5 seeds.

Usage:
    python examples/bench_mut_all_inits.py --out results/mut-all-inits-084 -j 16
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
from pyBlindOpt.callback import EmptySpaceMutation, StagnationTrigger

LANDSCAPES = [
    "sphere",
    "ellipsoid",
    "sparse_axis",
    "rosenbrock",
    "rastrigin",
    "schwefel",
    "ackley",
]

BASE_BUDGETS: dict[str, int] = {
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
    "ob_r1_best25": 3,
    "ob_r2_maximin25": 4,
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


def _run_optimizer(
    opt_name: str, objective, bounds: np.ndarray, pop: np.ndarray,
    n_pop: int, n_iter: int, seed: int, callbacks: list | None = None,
) -> float:
    cbs = callbacks or []
    p_copy = pop.copy()
    if opt_name == "hc":
        _, best = hc.hill_climbing(objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter, step_size=0.2, callback=cbs, seed=seed)
    elif opt_name == "ga":
        _, best = ga.genetic_algorithm(objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter, callback=cbs, seed=seed)
    elif opt_name == "pso":
        _, best = pso.particle_swarm_optimization(objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter, callback=cbs, seed=seed)
    elif opt_name == "gwo":
        _, best = gwo.grey_wolf_optimization(objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter, callback=cbs, seed=seed)
    elif opt_name == "de":
        _, best = de.differential_evolution(objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter, variant="best/1/bin", callback=cbs, seed=seed)
    elif opt_name == "aca":
        _, best = aca.andean_condor_algorithm(objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter, callback=cbs, seed=seed)
    elif opt_name == "jade":
        _, best = de.differential_evolution(
            objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter,
            variant="current-to-pbest/1/bin", parent_selection="tournament", policy="jade", p=0.1, callback=cbs, seed=seed,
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
        ("ob_r1_best25", lambda: init.oblesa(_counted, bounds, n_pop=n_pop, opp="quasi", rounds=1, n_ess=n_pop, scope="global", force_weight=1.0, selection="best", diversity_weight=0.25, seed=seed)),
        ("ob_r2_maximin25", lambda: init.oblesa(_counted, bounds, n_pop=n_pop, opp="quasi", rounds=2, n_ess=n_pop, scope="global", force_weight=1.0, selection="maximin", diversity_weight=0.25, seed=seed)),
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
        for base_arm, budget_mult in BASE_BUDGETS.items():
            t0 = time.perf_counter()
            best = _run_optimizer(opt_name, f, bounds, pops[base_arm], n_pop, n_iter, seed + 500)
            rows.append({
                "optimizer": opt_name,
                "function": fn_name,
                "dim": dim,
                "seed": seed,
                "arm": base_arm,
                "base_arm": base_arm,
                "mutated": False,
                "budget_mult": budget_mult,
                "init_evals": init_evals[base_arm],
                "init_best": init_bests[base_arm],
                "final_best": best,
                "mut_events": 0,
                "mut_replaced": 0,
                "init_ms": init_ms[base_arm],
                "opt_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
            cb = EmptySpaceMutation(
                bounds,
                trigger=StagnationTrigger(patience=10, cooldown=5, warmup=1),
                scope="envelope",
                envelope_pad=0.25,
                accept="better",
                seed=seed + 1000,
            )
            t1 = time.perf_counter()
            best_m = _run_optimizer(opt_name, f, bounds, pops[base_arm], n_pop, n_iter, seed + 500, [cb])
            rows.append({
                "optimizer": opt_name,
                "function": fn_name,
                "dim": dim,
                "seed": seed,
                "arm": f"{base_arm}_mut",
                "base_arm": base_arm,
                "mutated": True,
                "budget_mult": budget_mult,
                "init_evals": init_evals[base_arm],
                "init_best": init_bests[base_arm],
                "final_best": best_m,
                "mut_events": cb.events,
                "mut_replaced": cb.replaced,
                "init_ms": init_ms[base_arm],
                "opt_ms": round((time.perf_counter() - t1) * 1000.0, 2),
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


def _write_summary(rows: list[dict], out_path: str) -> None:
    cells_map: dict[tuple[str, str, int, int], dict[str, dict]] = collections.defaultdict(dict)
    for r in rows:
        cells_map[(r["optimizer"], r["function"], r["dim"], r["seed"])][r["arm"]] = r
    cells = list(cells_map.values())
    all_arms = list(BASE_BUDGETS) + [f"{a}_mut" for a in BASE_BUDGETS]
    n_cells = len(cells)
    rank_sum = dict.fromkeys(all_arms, 0.0)
    w_ref, l_ref = dict.fromkeys(all_arms, 0), dict.fromkeys(all_arms, 0)
    ratios: dict[str, list[float]] = {a: [] for a in all_arms}
    for m in cells:
        ranks = _midranks(np.array([m[a]["final_best"] for a in all_arms]))
        b0 = m["random"]["final_best"]
        for i, a in enumerate(all_arms):
            rank_sum[a] += ranks[i]
            v = m[a]["final_best"]
            tol = 1e-9 * max(1.0, abs(v), abs(b0))
            if v < b0 - tol:
                w_ref[a] += 1
            elif v > b0 + tol:
                l_ref[a] += 1
            ratios[a].append((v + 1e-12) / (b0 + 1e-12))

    lines = [f"=== OVERALL LEADERBOARD ({n_cells} cells, ref=random) ==="]
    for pos, a in enumerate(sorted(all_arms, key=lambda x: rank_sum[x]), 1):
        w, lo = w_ref[a], l_ref[a]
        wp = 100.0 * w / max(1, w + lo)
        lines.append(
            f"  #{pos:2d} {a:22s} | rank={rank_sum[a]/n_cells:5.2f} "
            f"| vs_random={w:4d}W/{lo:4d}L ({wp:5.1f}%) | med_ratio={float(np.median(ratios[a])):.4f}"
        )

    lines.append("")
    lines.append(f"=== PAIRED MUTATION GAIN (<arm>_mut vs <arm>, {n_cells} cells) ===")
    for base in BASE_BUDGETS:
        mut = f"{base}_mut"
        w = lo = t = act = 0
        mr = []
        for m in cells:
            va, vb = m[mut]["final_best"], m[base]["final_best"]
            if m[mut]["mut_replaced"] > 0:
                act += 1
            tol = 1e-9 * max(1.0, abs(va), abs(vb))
            if va < vb - tol:
                w += 1
            elif va > vb + tol:
                lo += 1
            else:
                t += 1
            mr.append((va + 1e-12) / (vb + 1e-12))
        wp = 100.0 * w / max(1, w + lo)
        lines.append(
            f"  {base:16s} | active={act:4d}/{n_cells} | {w:4d}W/{lo:4d}L/{t:4d}T ({wp:5.1f}%) | med_ratio={float(np.median(mr)):.4f}"
        )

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
    print(f"Running {len(tasks)} mut-all-inits cells ({2 * len(BASE_BUDGETS)} arms x {len(opts)} opts) on {args.jobs} workers...", flush=True)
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
