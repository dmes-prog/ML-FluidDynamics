"""Monte-Carlo benchmark: how often is the true flow case identified?

For every case, random parameters and measurement positions are drawn and
noise is added. Reports top-1 accuracy of the physical fit and top-3 recall
of the neural-network shortlist.

    python examples/benchmark.py [trials_per_case] [noise]
"""

import sys

import numpy as np

from mlfluiddynamics import list_cases, rank_cases, simulate
from mlfluiddynamics import FlowNet

trials = int(sys.argv[1]) if len(sys.argv) > 1 else 40
noise = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01

net = FlowNet.pretrained()
print(f"noise = {noise:.1%}, {trials} trials per case\n")
print(f"{'case':<20} {'fit top-1':>10} {'NN top-3':>10}")

rng = np.random.default_rng(123)
fit_hits = nn_hits = total = 0
for case in list_cases():
    fit_ok = nn_ok = 0
    for _ in range(trials):
        x, u, _ = simulate(case, n=int(rng.integers(15, 60)), noise=noise, rng=rng, random_x=True)
        fit_ok += rank_cases(x, u)[0].case.name == case.name
        nn_ok += case.name in [c.name for c in net.shortlist(x, u, k=3)]
    print(f"{case.name:<20} {fit_ok / trials:>10.0%} {nn_ok / trials:>10.0%}")
    fit_hits += fit_ok
    nn_hits += nn_ok
    total += trials
print(f"{'overall':<20} {fit_hits / total:>10.0%} {nn_hits / total:>10.0%}")
