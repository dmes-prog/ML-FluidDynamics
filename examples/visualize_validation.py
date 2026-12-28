"""Visualise one validation test: Womersley flow from an independent finite-difference solution.

    python examples/visualize_validation.py [output.png]

The reference data come from ``examples/reference_solvers.py`` (Crank-Nicolson time integration of the
pulsatile pipe-flow PDE), not from the analytical formula that mlfluiddynamics fits. The figure shows the data, the
fitted curves, the model ranking and the residuals of the best model, i.e. what ``tests/test_numerical_validation.py``
checks automatically.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mlfluiddynamics import detect_unknown, rank_cases
from reference_solvers import womersley_fd

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b8b8b8"

ALPHA, PHASE, NOISE, N = 6.0, 0.6, 0.01, 40


def main(out: str = "docs/validation_womersley.png") -> None:
    r, prof = womersley_fd(ALPHA, [PHASE], n_r=200, steps_per_period=2000, n_periods=10)
    rng = np.random.default_rng(3)
    x = np.linspace(0.0, 1.0, N)
    ref = np.interp(x, r, prof[0])
    u = ref + rng.normal(0.0, NOISE * np.max(np.abs(ref)), N)

    ranked = rank_cases(x, u)
    report = detect_unknown(ranked, x, u)
    best, second = ranked[0], ranked[1]
    xx = np.linspace(0.0, 1.0, 300)

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig = plt.figure(figsize=(11, 6.4), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[2.2, 1], hspace=0.38, wspace=0.28)

    ax = fig.add_subplot(gs[:, 0])
    ax.plot(r, prof[0], color=INK, lw=1.2, ls=(0, (1, 2)), label="finite-difference reference")
    ax.plot(x, u, "o", ms=4.5, mfc="white", mec=INK, mew=1.1, label=f"{N} noisy points ({NOISE:.0%})")
    ax.plot(xx, best.predict(xx), color=BLUE, lw=2.2,
            label=f"best fit: {best.case.name} (alpha = {best.params['alpha']:.2f}, true {ALPHA})")
    ax.plot(xx, second.predict(xx), color=ORANGE, lw=1.6, ls="--", label=f"runner-up: {second.case.name}")
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xlabel("radius  r / R")
    ax.set_ylabel("velocity (units of G R^2 / nu)")
    ax.legend(frameon=False, loc="lower left", fontsize=9, labelcolor=INK)
    ax.set_title("Data and fitted profiles", loc="left", fontsize=11, color=INK)

    ax2 = fig.add_subplot(gs[0, 1])
    weights = sorted(((f.weight, f.case.name) for f in ranked), reverse=True)
    names = [n for _, n in weights][::-1]
    vals = [w for w, _ in weights][::-1]
    ax2.barh(names, vals, color=[BLUE if n == best.case.name else GREY for n in names], height=0.62)
    for yy, v in enumerate(vals):
        if v > 0.005:
            ax2.text(v + 0.015, yy, f"{v:.2f}", va="center", fontsize=9, color=MUTED)
    ax2.text(1.1, 0.5, "all other cases\nhave weight < 0.001", ha="right", va="center", fontsize=9, color=MUTED)
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("BIC weight")
    ax2.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax2.spines[sp].set_visible(False)
    ax2.set_title(f"Ranking:  {report.verdict.value}", loc="left", fontsize=11, color=INK)

    ax3 = fig.add_subplot(gs[1, 1])
    res = (u - best.predict(x)) / np.max(np.abs(u)) * 100
    ax3.axhline(0, color=GRID, lw=1)
    ax3.plot(x, res, "o-", ms=3.5, lw=0.8, color=BLUE)
    ax3.set_xlabel("radius  r / R")
    ax3.set_ylabel("residual [% of peak]")
    ax3.set_title(f"Residuals (p = {report.candidates[0].p_value:.2f}, not structured)", loc="left",
                  fontsize=11, color=INK)
    for a in (ax, ax2, ax3):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(axis="y" if a is not ax2 else "x", color=GRID, lw=0.6)
        a.set_axisbelow(True)

    fig.suptitle(f"Validation test: Womersley flow (alpha = {ALPHA}, phase {PHASE} rad) from an independent "
                 "finite-difference solution", x=0.06, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"saved {out}; best {best.case.name}, verdict {report.verdict.value}, "
          f"alpha {best.params['alpha']:.3f}, rmse {best.rmse:.3g}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
