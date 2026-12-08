"""Slurm sweep: SOTA pure-NumPy baselines vs clean OBLESA configs on ESS >= 0.8.4.

Benchmarks 28 paired, budget-matched arms (1N samplers, 2N SOTA OBL, 4N SOTA
baselines, 3N clean OBLESA, and 4N clean OBLESA vs legacy opp_ess=True) across
7 optimizers, 7 off-center landscapes, d in {5, 10, 30, 64, 100, 200}, and 10 seeds.

Usage:
    python examples/bench_sota_oblesa.py --out results/sota-oblesa-084 -j 32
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
    "random4x": 4,
    "qobl4x": 4,
    "cobl4x": 4,
    "sobol_qobl4x": 4,
    "ob3_qobl_fw0.5": 3,
    "ob3_qobl_fw1.0": 3,
    "ob3_none_r2": 3,
    "ob3_mlhs_cobl": 3,
    "ob4_legacy_oe1": 4,
    "ob4_qobl_r2_fw0.5": 4,
    "ob4_qobl_r2_fw1.0": 4,
    "ob4_qobl_r2_p0.5": 4,
    "ob4_qobl_n2": 4,
    "ob4_none_r3": 4,
    "ob4_mlhs_r2": 4,
    "ob4_sobol_r2": 4,
    "ob4_qobl_r2_thin": 4,
    "ob4_rand_null": 4,
}

MUTATION_ARMS: dict[str, str] = {
    "mut_env": "random",
    "comb_ob4_qobl_env": "ob4_qobl_r2_fw1.0",
    "comb_ob4_mlhs_env": "ob4_mlhs_r2",
    "comb_ob4_none_env": "ob4_none_r3",
}

ALL_ARM_BUDGETS: dict[str, int] = {
    **ARM_BUDGETS,
    **{k: ARM_BUDGETS[v] for k, v in MUTATION_ARMS.items()},
}


def _make_objective(name: str, dim: int, shift: np.ndarray):
    if name == "ellipsoid":
        weights = np.geomspace(1.0, 1e4, dim)

        def _ellip(x: np.ndarray) -> np.ndarray:
            z = np.atleast_2d(x) - shift
            return np.sum(weights * (z * z), axis=1)

        return _ellip

    if name == "sparse_axis":
        k_active = max(1, dim // 5)
        weights = np.ones(dim)
        weights[:k_active] = 100.0
        weights[k_active:] = 0.01

        def _sparse(x: np.ndarray) -> np.ndarray:
            z = np.atleast_2d(x) - shift
            return np.sum(weights * (z * z), axis=1)

        return _sparse

    base_fn = getattr(functions, name)

    def _shifted(x: np.ndarray) -> np.ndarray:
        return base_fn(np.atleast_2d(x) - shift)

    return _shifted


def _random4x(f, bounds: np.ndarray, n_pop: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pool = utils.RandomSampler(rng).sample(4 * n_pop, bounds)
    scores = np.concatenate([f(pool[i : i + n_pop]) for i in range(0, 4 * n_pop, n_pop)])
    idx = utils.select_indices(pool, scores, n_pop, selection="best", diversity_weight=0.0, rng=rng)
    return pool[idx]


def _run_optimizer(
    opt_name: str,
    objective,
    bounds: np.ndarray,
    pop: np.ndarray,
    n_pop: int,
    n_iter: int,
    seed: int,
    callbacks: list | None = None,
) -> float:
    cbs = callbacks or []
    p_copy = pop.copy()
    if opt_name == "hc":
        _, best = hc.hill_climbing(
            objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter,
            step_size=0.2, callback=cbs, seed=seed,
        )
    elif opt_name == "ga":
        _, best = ga.genetic_algorithm(
            objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter,
            callback=cbs, seed=seed,
        )
    elif opt_name == "pso":
        _, best = pso.particle_swarm_optimization(
            objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter,
            callback=cbs, seed=seed,
        )
    elif opt_name == "gwo":
        _, best = gwo.grey_wolf_optimization(
            objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter,
            callback=cbs, seed=seed,
        )
    elif opt_name == "de":
        _, best = de.differential_evolution(
            objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter,
            variant="best/1/bin", callback=cbs, seed=seed,
        )
    elif opt_name == "aca":
        _, best = aca.andean_condor_algorithm(
            objective, bounds, population=p_copy, n_pop=n_pop, n_iter=n_iter,
            callback=cbs, seed=seed,
        )
    elif opt_name == "jade":
        _, best = de.differential_evolution(
            objective,
            bounds,
            population=p_copy,
            n_pop=n_pop,
            n_iter=n_iter,
            variant="current-to-pbest/1/bin",
            parent_selection="tournament",
            policy="jade",
            p=0.1,
            callback=cbs,
            seed=seed,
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
        ("random4x", lambda: _random4x(_counted, bounds, n_pop, seed)),
        ("qobl4x", lambda: init.quasi_opposition_based(_counted, bounds, n_pop=n_pop, seed=seed, n_rounds=2)),
        ("cobl4x", lambda: init.centroid_opposition_based(_counted, bounds, n_pop=n_pop, seed=seed, n_rounds=2)),
        (
            "sobol_qobl4x",
            lambda: init.quasi_opposition_based(
                _counted,
                bounds,
                population=utils.SobolSampler(_rng(), scramble="lms"),
                n_pop=n_pop,
                seed=seed,
                n_rounds=2,
            ),
        ),
        (
            "ob3_qobl_fw0.5",
            lambda: init.oblesa(
                _counted, bounds, n_pop=n_pop, opp="quasi", opp_ess=False, rounds=1,
                n_ess=n_pop, force_weight=0.5, diversity_weight=0.1, seed=seed,
            ),
        ),
        (
            "ob3_qobl_fw1.0",
            lambda: init.oblesa(
                _counted, bounds, n_pop=n_pop, opp="quasi", opp_ess=False, rounds=1,
                n_ess=n_pop, force_weight=1.0, diversity_weight=0.1, seed=seed,
            ),
        ),
        (
            "ob3_none_r2",
            lambda: init.oblesa(
                _counted, bounds, n_pop=n_pop, opp="none", opp_ess=False, rounds=2,
                n_ess=n_pop, force_weight=1.0, diversity_weight=0.1, seed=seed,
            ),
        ),
        (
            "ob3_mlhs_cobl",
            lambda: init.oblesa(
                _counted, bounds, population=utils.MaximinLHSSampler(_rng()), n_pop=n_pop,
                opp="centroid", opp_ess=False, rounds=1, n_ess=n_pop,
                force_weight=1.0, diversity_weight=0.1, seed=seed,
            ),
        ),
        (
            "ob4_legacy_oe1",
            lambda: init.oblesa(
                _counted, bounds, n_pop=n_pop, opp="quasi", opp_ess=True, rounds=1,
                n_ess=n_pop, force_weight=0.25, diversity_weight=0.1, seed=seed,
            ),
        ),
        (
            "ob4_qobl_r2_fw0.5",
            lambda: init.oblesa(
                _counted, bounds, n_pop=n_pop, opp="quasi", opp_ess=False, rounds=2,
                n_ess=n_pop, force_weight=0.5, diversity_weight=0.1, seed=seed,
            ),
        ),
        (
            "ob4_qobl_r2_fw1.0",
            lambda: init.oblesa(
                _counted, bounds, n_pop=n_pop, opp="quasi", opp_ess=False, rounds=2,
                n_ess=n_pop, force_weight=1.0, diversity_weight=0.1, seed=seed,
            ),
        ),
        (
            "ob4_qobl_r2_p0.5",
            lambda: init.oblesa(
                _counted, bounds, n_pop=n_pop, opp="quasi", opp_ess=False, rounds=2,
                n_ess=n_pop, force_weight=1.0, p=0.5, diversity_weight=0.1, seed=seed,
            ),
        ),
        (
            "ob4_qobl_n2",
            lambda: init.oblesa(
                _counted, bounds, n_pop=n_pop, opp="quasi", opp_ess=False, rounds=1,
                n_ess=2 * n_pop, force_weight=1.0, diversity_weight=0.1, seed=seed,
            ),
        ),
        (
            "ob4_none_r3",
            lambda: init.oblesa(
                _counted, bounds, n_pop=n_pop, opp="none", opp_ess=False, rounds=3,
                n_ess=n_pop, force_weight=1.0, diversity_weight=0.1, seed=seed,
            ),
        ),
        (
            "ob4_mlhs_r2",
            lambda: init.oblesa(
                _counted, bounds, population=utils.MaximinLHSSampler(_rng()), n_pop=n_pop,
                opp="quasi", opp_ess=False, rounds=2, n_ess=n_pop,
                force_weight=1.0, diversity_weight=0.1, seed=seed,
            ),
        ),
        (
            "ob4_sobol_r2",
            lambda: init.oblesa(
                _counted, bounds, population=utils.SobolSampler(_rng(), scramble="lms"), n_pop=n_pop,
                opp="centroid", opp_ess=False, rounds=2, n_ess=n_pop,
                force_weight=1.0, diversity_weight=0.1, seed=seed,
            ),
        ),
        (
            "ob4_qobl_r2_thin",
            lambda: init.oblesa(
                _counted, bounds, n_pop=n_pop, opp="quasi", opp_ess=False, rounds=2,
                n_ess=n_pop, force_weight=1.0, anchors=n_pop, elite_ratio=0.5,
                diversity_weight=0.1, seed=seed,
            ),
        ),
        (
            "ob4_rand_null",
            lambda: init.oblesa(
                _counted, bounds, n_pop=n_pop, opp="quasi", opp_ess=False, rounds=2,
                n_ess=n_pop, engine=init.uniform_engine, diversity_weight=0.1, seed=seed,
            ),
        ),
    ]
    pops: dict[str, np.ndarray] = {}
    init_evals: dict[str, int] = {}
    init_ms: dict[str, float] = {}
    for name, fn in specs:
        evals[0] = 0
        t0 = time.perf_counter()
        pops[name] = fn()  # type: ignore[operator]
        init_ms[name] = round((time.perf_counter() - t0) * 1000.0, 2)
        init_evals[name] = evals[0]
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
                "mut_events": 0,
                "mut_replaced": 0,
                "init_ms": init_ms[arm_name],
                "opt_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
        for arm_name, base_arm in MUTATION_ARMS.items():
            cb = EmptySpaceMutation(
                bounds,
                trigger=StagnationTrigger(patience=10, cooldown=5, warmup=1),
                scope="envelope",
                envelope_pad=0.25,
                accept="better",
                seed=seed + 1000,
            )
            t0 = time.perf_counter()
            best = _run_optimizer(opt_name, f, bounds, pops[base_arm], n_pop, n_iter, seed + 500, [cb])
            rows.append({
                "optimizer": opt_name,
                "function": fn_name,
                "dim": dim,
                "seed": seed,
                "arm": arm_name,
                "budget_mult": ARM_BUDGETS[base_arm],
                "init_evals": init_evals[base_arm],
                "init_best": init_bests[base_arm],
                "final_best": best,
                "mut_events": cb.events,
                "mut_replaced": cb.replaced,
                "init_ms": init_ms[base_arm],
                "opt_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
    return rows


def _format_block(title: str, cells: list[dict[str, dict]], arms: list[str], ref: str) -> list[str]:
    n_cells = len(cells)
    rank_sum = dict.fromkeys(arms, 0.0)
    w_ref, l_ref = dict.fromkeys(arms, 0), dict.fromkeys(arms, 0)
    ratios: dict[str, list[float]] = {a: [] for a in arms}
    init_times: dict[str, list[float]] = {a: [] for a in arms}

    for m in cells:
        vals = np.array([m[a]["final_best"] for a in arms])
        order = np.argsort(vals)
        ranks = np.empty(len(arms))
        ranks[order] = np.arange(1, len(arms) + 1)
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
    for a in sorted(arms, key=lambda x: rank_sum[x]):
        w, lo = w_ref[a], l_ref[a]
        wp = 100.0 * w / max(1, w + lo)
        lines.append(
            f"  {a:18s} | b={ALL_ARM_BUDGETS[a]}N | rank={rank_sum[a]/n_cells:5.2f} "
            f"| vs_{ref}={w:4d}W/{lo:4d}L ({wp:5.1f}%) "
            f"| med_ratio={float(np.median(ratios[a])):.4f} | med_ms={float(np.median(init_times[a])):6.2f}"
        )
    return lines


def _head_to_head(cells: list[dict[str, dict]], pairs: list[tuple[str, str]]) -> list[str]:
    lines = ["=== HEAD-TO-HEAD ==="]
    for a, b in pairs:
        w, lo, t = 0, 0, 0
        ratios = []
        for m in cells:
            va, vb = m[a]["final_best"], m[b]["final_best"]
            tol = 1e-9 * max(1.0, abs(va), abs(vb))
            if va < vb - tol:
                w += 1
            elif va > vb + tol:
                lo += 1
            else:
                t += 1
            ratios.append((va + 1e-12) / (vb + 1e-12))
        wp = 100.0 * w / max(1, w + lo)
        lines.append(f"  {a:18s} vs {b:18s} | {w:4d}W/{lo:4d}L/{t:4d}T ({wp:5.1f}%) | med_ratio={float(np.median(ratios)):.4f}")
    return lines


def _write_summary(rows: list[dict], out_path: str) -> None:
    cells_map: dict[tuple[str, str, int, int], dict[str, dict]] = collections.defaultdict(dict)
    for r in rows:
        cells_map[(r["optimizer"], r["function"], r["dim"], r["seed"])][r["arm"]] = r
    cells = list(cells_map.values())
    all_arms = list(ALL_ARM_BUDGETS)
    lines = _format_block("OVERALL LEADERBOARD", cells, all_arms, "random")

    for b_mult, ref in ((1, "random"), (2, "qobl"), (3, "ob3_qobl_fw1.0"), (4, "qobl4x")):
        sub_arms = [a for a, bm in ARM_BUDGETS.items() if bm == b_mult]
        lines.append("")
        lines.extend(_format_block(f"BUDGET {b_mult}N", cells, sub_arms, ref))

    mut_block = [
        "random", "qobl4x", "mut_env", "ob4_qobl_r2_fw1.0", "comb_ob4_qobl_env",
        "ob4_mlhs_r2", "comb_ob4_mlhs_env", "ob4_none_r3", "comb_ob4_none_env",
    ]
    lines.append("")
    lines.extend(_format_block("MUTATION & COMBINED", cells, mut_block, "random"))

    dims = sorted({r["dim"] for r in rows})
    for d in dims:
        d_cells = [m for k, m in cells_map.items() if k[2] == d]
        lines.append("")
        lines.extend(_format_block(f"DIM={d}", d_cells, all_arms, "qobl4x"))

    lines.append("")
    lines.extend(_head_to_head(cells, [
        ("ob4_qobl_r2_fw1.0", "ob4_legacy_oe1"),
        ("ob4_qobl_r2_fw0.5", "ob4_legacy_oe1"),
        ("ob4_qobl_r2_thin", "ob4_qobl_r2_fw1.0"),
        ("ob4_qobl_r2_fw1.0", "qobl4x"),
        ("ob4_qobl_r2_fw1.0", "sobol_qobl4x"),
        ("ob4_qobl_r2_fw1.0", "ob4_rand_null"),
        ("ob4_mlhs_r2", "ob4_qobl_r2_fw1.0"),
        ("ob4_sobol_r2", "ob4_qobl_r2_fw1.0"),
        ("mut_env", "random"),
        ("comb_ob4_qobl_env", "ob4_qobl_r2_fw1.0"),
        ("comb_ob4_mlhs_env", "ob4_mlhs_r2"),
        ("comb_ob4_none_env", "ob4_none_r3"),
        ("comb_ob4_qobl_env", "qobl4x"),
    ]))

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
    dims = [10] if args.smoke else [5, 10, 30, 64, 100, 200]
    seeds = [0] if args.smoke else list(range(10))
    opts = ["hc", "de"] if args.smoke else ["hc", "ga", "pso", "gwo", "de", "aca", "jade"]
    n_pop, n_iter = (12, 20) if args.smoke else (30, 500)

    tasks = [(fn, d, s, opts, n_pop, n_iter) for fn in funcs for d in dims for s in seeds]
    print(f"Running {len(tasks)} sota-oblesa cells ({len(ALL_ARM_BUDGETS)} arms x {len(opts)} opts) on {args.jobs} workers...", flush=True)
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
