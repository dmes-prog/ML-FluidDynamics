"""Does the network's parameter guess help the physical fit?

Three ways to fit the same noisy data are compared:

  A  all 8 cases, default multi-start        (the baseline)
  B  NN shortlist (3 cases) + guessed start  + default multi-start
  C  NN shortlist (3 cases) + guessed start only (single start per case)

Reported: how often the best case is the true one, how often the best RMSE is within 5 % of the
baseline's best RMSE (i.e. the fit did not end in a worse local minimum), and the time per data set.

    python examples/benchmark_starts.py [trials_per_case] [noise]
"""

import sys
import time

import numpy as np

from mlfluiddynamics import FlowNet, list_cases, rank_cases, simulate
from mlfluiddynamics.nn import _sample_params

trials = int(sys.argv[1]) if len(sys.argv) > 1 else 40
noise = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
net = FlowNet.pretrained()


def run(label, sampler):
    rng = np.random.default_rng(2024)
    stats = {v: {"hit": 0, "close": 0, "time": 0.0} for v in "ABC"}
    total = 0
    for case in list_cases():
        for _ in range(trials):
            x, u, _ = simulate(case, sampler(case, rng), n=int(rng.integers(15, 60)),
                               noise=noise, rng=rng, random_x=True)
            runs = {}
            t = time.perf_counter()
            runs["A"] = rank_cases(x, u)
            stats["A"]["time"] += time.perf_counter() - t
            t = time.perf_counter()
            runs["B"] = net.rank(x, u, k=3, multistart=True)
            stats["B"]["time"] += time.perf_counter() - t
            t = time.perf_counter()
            runs["C"] = net.rank(x, u, k=3, multistart=False)
            stats["C"]["time"] += time.perf_counter() - t
            base = runs["A"][0].rmse
            for v in "ABC":
                stats[v]["hit"] += runs[v][0].case.name == case.name
                stats[v]["close"] += runs[v][0].rmse <= 1.05 * base + 1e-12
            total += 1
    print(f"\n{label}  (noise {noise:.1%}, {total} data sets)")
    print(f"  {'variant':<42} {'true case':>9} {'RMSE ok':>8} {'ms/set':>8}")
    names = {"A": "A  all cases, multi-start", "B": "B  NN shortlist + guess + multi-start",
             "C": "C  NN shortlist + guess only"}
    for v in "ABC":
        s = stats[v]
        print(f"  {names[v]:<42} {s['hit'] / total:>9.0%} {s['close'] / total:>8.0%} {1000 * s['time'] / total:>8.1f}")


run("narrow parameter ranges (library defaults)", lambda case, rng: case.sample_params(rng))
run("wide parameter ranges (training ranges)", _sample_params)
