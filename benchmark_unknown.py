"""Calibrate the unknown-flow detector on synthetic data.

False alarms: profiles from the ten library cases (should be flagged at most
~alpha of the time). Detection: profiles from physically plausible models that
are NOT in the library. Synthetic self-consistency only - not real data.

    python examples/benchmark_unknown.py --trials 60
"""
from __future__ import annotations

import argparse

import numpy as np

from mlfluiddynamics import list_cases, rank_cases, simulate
from mlfluiddynamics.unknown import detect_unknown

OUTSIDE = {
    # name: f(xi) -> normalised velocity (none of these is in the library)
    "wall slip (linear, u(0)!=0)": lambda s: 0.35 + 0.65 * s,
    "jet / wake (Gaussian)": lambda s: np.exp(-((s - 0.5) / 0.18) ** 2),
    "suction layer 1-exp(-6s)": lambda s: 1.0 - np.exp(-6.0 * s),
    "Poiseuille + 15 % bump": lambda s: 4 * s * (1 - s) + 0.15 * np.exp(-((s - 0.7) / 0.08) ** 2),
    "oscillating (secondary flow)": lambda s: np.sin(2.5 * np.pi * s) * np.exp(-s) + 0.2,
    "back-flow (cubic)": lambda s: 6.0 * s * (1 - s) * (1 - 2.2 * s) + 0.5 * s,
    "two-layer (stratified)": lambda s: np.where(s < 0.4, 2.0 * s, 0.8 + 0.2 * (s - 0.4) / 0.6),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--points", type=int, default=40)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    xi = np.linspace(0, 1, a.points)
    noises = (0.005, 0.01, 0.03, 0.05)

    print(f"alpha={a.alpha}, {a.points} points, {a.trials} trials per cell, seed {a.seed}\n")
    print("FALSE ALARMS (library data; share flagged UNKNOWN / not KNOWN):")
    print(f"{'noise':>7}" + "".join(f"{n:>9.1%}" for n in noises))
    fa_unknown, fa_notknown = [], []
    for noise in noises:
        u_cnt = nk_cnt = tot = 0
        for case in list_cases():
            for _ in range(max(a.trials // 4, 5)):
                x, u, _p = simulate(case, n=a.points, noise=noise, rng=rng)
                rep = detect_unknown(rank_cases(x, u), x, u, alpha=a.alpha)
                u_cnt += rep.is_unknown
                nk_cnt += rep.verdict.value != "KNOWN"
                tot += 1
        fa_unknown.append(u_cnt / tot)
        fa_notknown.append(nk_cnt / tot)
    print(f"{'UNKNOWN':>7}" + "".join(f"{v:>9.1%}" for v in fa_unknown))
    print(f"{'!KNOWN':>7}" + "".join(f"{v:>9.1%}" for v in fa_notknown))

    print("\nDETECTION (out-of-library data; share not called KNOWN / called UNKNOWN):")
    print(f"{'profile':<32}" + "".join(f"{n:>13.1%}" for n in noises))
    for name, f in OUTSIDE.items():
        cells = []
        for noise in noises:
            nk = un = 0
            for _ in range(a.trials):
                amp = rng.uniform(0.8, 1.2)
                u0 = amp * f(xi)
                x = xi * rng.uniform(0.5, 2.0)
                u = u0 + rng.normal(0, noise * np.max(np.abs(u0)), xi.size)
                rep = detect_unknown(rank_cases(x, u), x, u, alpha=a.alpha)
                nk += rep.verdict.value != "KNOWN"
                un += rep.is_unknown
            cells.append(f"{nk / a.trials:>6.0%}/{un / a.trials:<5.0%}")
        print(f"{name:<32}" + "".join(f"{c:>13}" for c in cells))


if __name__ == "__main__":
    main()
