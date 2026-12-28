"""End-to-end demo: synthetic noisy duct profile -> best-matching flow profile.

Run from the repository root after ``pip install -e .[dev]``::

    python examples/demo.py
"""

from pathlib import Path

from mlfluiddynamics import CASES, format_ranking, load_csv, rank_cases, save_csv, simulate
from mlfluiddynamics import FlowNet
from mlfluiddynamics.plotting import plot_ranking

ROOT = Path(__file__).resolve().parent
DOCS = ROOT.parent / "docs"
DOCS.mkdir(exist_ok=True)

# 1. Generate a synthetic turbulent-duct profile: radius 0.1 m, centreline speed 12 m/s,
#    1/7 power law, 1 % sensor noise, 25 scattered probe positions.
x, u, _ = simulate(
    CASES["power_law"], (12.0, 1 / 7), n=25, noise=0.01, rng=42, random_x=True, length=0.1
)
csv_path = ROOT / "synthetic_turbulent_duct.csv"
save_csv(csv_path, x, u, header=("distance_from_wall_m", "velocity_m_per_s"))

# 2. Classical assignment: fit every analytical profile, rank by BIC.
x, u = load_csv(csv_path)
ranking = rank_cases(x, u)
print("Physical fit of all cases:\n")
print(format_ranking(ranking, top=5))

# 3. Neural-network recognition (FlowNet, pretrained), then physical refinement of the short list.
net = FlowNet.pretrained()
print("\nFlowNet probabilities:", {k: round(v, 3) for k, v in net.predict_proba(x, u).items() if v > 0.001})
shortlist = net.shortlist(x, u, k=3)
print("NN shortlist:", ", ".join(c.name for c in shortlist))
print("\nRefined ranking of the short list:\n")
print(format_ranking(rank_cases(x, u, cases=shortlist)))

plot_ranking(
    x, u, ranking, DOCS / "demo.png", top=3,
    xlabel="distance from wall [m]", ylabel="velocity [m/s]",
)
print(f"\nPlot written to {DOCS / 'demo.png'}")
