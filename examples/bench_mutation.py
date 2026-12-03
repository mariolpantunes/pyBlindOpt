"""Does `EmptySpaceMutation` help SHADE on the benchmark functions?

Each run is SHADE (or JADE with BENCH_POLICY=jade) (`current-to-pbest/1/bin`, tournament parents) for a fixed
number of epochs, with and without the callback, from the same seed. The
callback adds `fraction * n_pop` evaluations per event, so the evaluation
count is reported next to the final score.

Paired per (function, dimension, seed): a win is a final best lower by more
than 1e-12 (relative to the larger magnitude), a loss the opposite.

Usage::

    python examples/bench_mutation.py [-j 8] [-o /tmp/bench_mutation.json]
"""

import argparse
import json
import multiprocessing
import os

import numpy as np

from pyBlindOpt import de, functions
from pyBlindOpt.callback import EmptySpaceMutation, ProbabilisticTrigger

FUNCTIONS = ["sphere", "rastrigin", "ackley", "rosenbrock", "griewank", "styblinski_tang", "levy", "zakharov",
             "dixon_price", "schwefel", "lunacek_bi_rastrigin"]
DIMS = [10, 30]
SEEDS = range(15)
PROBS = [0.0, 0.1, 0.3]
POLICY = os.environ.get("BENCH_POLICY", "shade")
N_POP, N_ITER = 32, 300


def run(task: tuple[str, int, int, float]) -> dict:
    """One SHADE run; returns the final best and the evaluation count."""
    name, dim, seed, prob = task
    f = getattr(functions, name)
    calls = [0]

    def objective(x):
        x = np.atleast_2d(x)
        calls[0] += x.shape[0]
        return f(x)

    bounds = np.array([[-5.0, 5.0]] * dim)
    if prob > 0:
        cbs = [
            EmptySpaceMutation(
                bounds,
                trigger=ProbabilisticTrigger(probability=prob, seed=seed + 1000),
                seed=seed + 1000,
            )
        ]
    else:
        cbs = []
    _, best = de.differential_evolution(objective, bounds, variant="current-to-pbest/1/bin",
                                        parent_selection="tournament", policy=POLICY, p=0.1,
                                        n_pop=N_POP, n_iter=N_ITER, callback=cbs, seed=seed)
    return {"f": name, "d": dim, "seed": seed, "prob": prob, "best": float(best), "evals": calls[0]}


def report(rows: list[dict]) -> None:
    """Median final best and paired wins and losses of each probability against no mutation."""
    by = {(r["f"], r["d"], r["seed"], r["prob"]): r for r in rows}
    print(f"{'function':22s} {'d':>3s} {'prob':>5s} {'median best':>12s} {'base median':>12s} {'win':>4s} {'loss':>4s} {'evals':>7s}")
    totals = {p: [0, 0, 0] for p in PROBS[1:]}
    for name in FUNCTIONS:
        for dim in DIMS:
            base = [by[(name, dim, s, 0.0)]["best"] for s in SEEDS]
            for prob in PROBS[1:]:
                got = [by[(name, dim, s, prob)]["best"] for s in SEEDS]
                tol = [1e-12 * max(1.0, abs(a), abs(b)) for a, b in zip(got, base, strict=True)]
                win = sum(a < b - t for a, b, t in zip(got, base, tol, strict=True))
                loss = sum(a > b + t for a, b, t in zip(got, base, tol, strict=True))
                ev = np.mean([by[(name, dim, s, prob)]["evals"] for s in SEEDS])
                totals[prob][0] += win
                totals[prob][1] += loss
                totals[prob][2] += len(got)
                print(f"{name:22s} {dim:3d} {prob:5.1f} {np.median(got):12.4g} {np.median(base):12.4g} {win:4d} {loss:4d} {ev:7.0f}")
    base_evals = N_POP + N_POP * N_ITER
    for prob, (win, loss, n) in totals.items():
        print(f"prob {prob}: wins {win}, losses {loss}, ties {n - win - loss} of {n} paired runs (base {base_evals} evals)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("-o", default="/tmp/bench_mutation.json")
    args = ap.parse_args()
    tasks = [(f, d, s, p) for f in FUNCTIONS for d in DIMS for s in SEEDS for p in PROBS]
    with multiprocessing.get_context("spawn").Pool(args.j) as pool:
        rows = pool.map(run, tasks, chunksize=4)
    with open(args.o, "w") as fh:
        json.dump(rows, fh)
    report(rows)


if __name__ == "__main__":
    main()
