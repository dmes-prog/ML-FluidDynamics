"""Deciding whether a result is unambiguous, and how to resolve an ambiguity by measuring more.

Some flow cases produce almost the same curve within the measurement noise (e.g. Stokes' first and second
problem, or Couette flow and a Couette-Poiseuille flow with a small pressure gradient). No method can tell
such profiles apart from the data alone, so an honest result says so instead of forcing a choice:

* :func:`decide` marks a result as *not unambiguous* when the score of the best case is below a threshold and
  lists the cases that cannot be ruled out.
* :func:`suggest_positions` proposes where to add measurement points so that the two leading candidates
  differ most, and estimates how many points are needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .fitting import FitResult

__all__ = ["Decision", "Suggestion", "decide", "suggest_positions"]


def _score(result: FitResult) -> float:
    """Combined network x BIC score if available, otherwise the BIC weight."""
    return result.score if np.isfinite(result.score) else result.weight


@dataclass(frozen=True)
class Decision:
    """Outcome of :func:`decide`."""

    best: FitResult
    ranking: list[FitResult]  # sorted by score, best first
    decided: bool  # best score >= threshold
    threshold: float
    alternatives: list[str]  # other cases that cannot be ruled out (score >= alt_min)

    @property
    def score(self) -> float:
        return _score(self.best)

    @property
    def message(self) -> str:
        name = self.best.case.name
        if self.decided:
            return f"Decision: {name} (score {self.score:.2f})"
        others = ", ".join(f"{r.case.name} {_score(r):.2f}" for r in self.ranking[1:] if r.case.name in self.alternatives)
        text = f"NOT UNAMBIGUOUS (threshold {self.threshold:.2f}): {name} {self.score:.2f}"
        return text + (f"; cannot be ruled out: {others}" if others else "")


def decide(ranked: list[FitResult], threshold: float = 0.9, alt_min: float = 0.05) -> Decision:
    """Turn a ranking into a decision.

    ``ranked`` comes from :meth:`mlfluiddynamics.nn.FlowNet.identify` (combined score) or from
    :func:`mlfluiddynamics.fitting.rank_cases` (BIC weights, which are far more confident and therefore flag
    ambiguity much less often). ``threshold`` is the minimum score of the best case for a decision;
    ``alt_min`` the minimum score for another case to count as "cannot be ruled out". The score is a ranking
    criterion, not a calibrated probability.
    """
    if not ranked:
        raise ValueError("ranking is empty")
    ranking = sorted(ranked, key=lambda r: -_score(r))
    best = ranking[0]
    alternatives = [r.case.name for r in ranking[1:] if _score(r) >= alt_min]
    return Decision(best, ranking, _score(best) >= threshold, threshold, alternatives)


@dataclass(frozen=True)
class Suggestion:
    """Where to measure next to separate two candidate profiles."""

    first: str
    second: str
    positions: list[float]  # in the units of the measurement positions
    separation: list[float]  # (difference of the two fits / sigma)^2 contributed by one point at each position
    current_separation: float  # same measure summed over the existing points (NaN if positions were not given)
    points_needed: int | None  # extra points at the best position to reach the target; None if hopeless
    sigma: float
    target: float

    def describe(self, unit: str = "") -> str:
        u = f" {unit}" if unit else ""
        pos = ", ".join(f"{p:.4g}" for p in self.positions)
        text = f"To separate {self.first} from {self.second}, add measurements near: {pos}{u}."
        if np.isfinite(self.current_separation):
            text += f" Current separation {self.current_separation:.1f} (about {self.target:.0f} or more is clear)."
        if self.points_needed is None:
            text += " The two profiles are too similar for additional points of this kind to help."
        elif self.points_needed == 0:
            text += " The existing data already separate them."
        else:
            text += f" Roughly {self.points_needed} extra points at the best position would be needed."
        return text + (" (Heuristic: assumes the fitted parameters stay fixed; after refitting the "
                       "separation is usually smaller.)")


def suggest_positions(
    first: FitResult,
    second: FitResult,
    x=None,
    n: int = 5,
    min_separation: float = 0.04,
    target: float = 9.0,
    grid: int = 800,
) -> Suggestion:
    """Positions where the fitted profiles of two candidates differ most relative to the noise.

    The noise level is estimated by the smaller RMSE of the two fits. One point at ``x`` adds
    ``(f1(x) - f2(x))^2 / sigma^2`` to the separation of the two hypotheses (their chi-squared difference
    if one of them were true); a separation of about 9 (3 sigma) is a clear distinction. The result is a
    heuristic: it assumes that one of the two candidates is the truth and that the noise is Gaussian.

    ``x`` are the existing measurement positions (optional, used for the current separation);
    ``min_separation`` is the minimum distance between suggested positions as a fraction of the domain.
    """
    norm = first.norm
    sigma = max(min(first.rmse, second.rmse), 1e-12 * max(abs(norm.scale), 1.0))
    xs = np.linspace(norm.x0, norm.x1, grid)
    gain = ((first.predict(xs) - second.predict(xs)) / sigma) ** 2

    chosen: list[int] = []
    min_dist = min_separation * (norm.x1 - norm.x0)
    for i in np.argsort(-gain):
        if all(abs(xs[i] - xs[j]) >= min_dist for j in chosen):
            chosen.append(int(i))
            if len(chosen) == n:
                break

    if x is None:
        current = float("nan")
    else:
        xv = np.asarray(x, dtype=float)
        current = float(np.sum(((first.predict(xv) - second.predict(xv)) / sigma) ** 2))
    best = float(gain[chosen[0]])
    base = 0.0 if not np.isfinite(current) else current
    needed = None
    if best > 0:
        k = math.ceil(max(target - base, 0.0) / best)
        needed = k if k <= 10_000 else None
    return Suggestion(
        first=first.case.name,
        second=second.case.name,
        positions=[float(xs[i]) for i in chosen],
        separation=[float(gain[i]) for i in chosen],
        current_separation=current,
        points_needed=needed,
        sigma=float(sigma),
        target=target,
    )
