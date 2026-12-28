"""Plot helpers (require matplotlib)."""

from __future__ import annotations

import numpy as np

__all__ = ["plot_ranking"]


def plot_ranking(x, u, results, path, top: int = 3, xlabel: str = "position", ylabel: str = "velocity") -> None:
    """Save a figure of the measurements and the best ``top`` fitted profiles."""
    from matplotlib.figure import Figure

    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    fig = Figure(figsize=(6.4, 4.2), dpi=150)
    ax = fig.subplots()
    ax.scatter(x, u, s=18, color="black", zorder=3, label="measurements")
    xx = np.linspace(x.min(), x.max(), 300)
    for r in results[:top]:
        ax.plot(xx, r.predict(xx), lw=1.8, label=f"{r.case.name}  (weight {r.weight:.2f})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
