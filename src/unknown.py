"""Unknown-flow detector: does *any* candidate model describe the data?

BIC (and the network) only rank the supplied candidates. This module asks the
opposite question: are the residuals of a candidate compatible with pure
measurement noise? A candidate is *rejected* if one of these tests is
significant at level ``alpha``:

1. **Residual structure** - regression F-test of the residuals on low-order
   Chebyshev polynomials (degrees 2, 4, 8, Bonferroni-corrected). Smooth
   systematic misfit shows up as explained residual variance.
2. **Runs test** (Wald-Wolfowitz, one-sided) - too few sign changes of the
   residuals indicate long systematic stretches.
3. **Chi-square test** - only if the noise standard deviation is known
   independently (``noise_std``, velocity units).

The verdict is ``UNKNOWN`` only if *every* candidate that was supplied is
rejected *and* the best candidate's systematic error exceeds ``tolerance``
(fraction of the peak velocity). If some candidate survives, the verdict is
``KNOWN`` (the first surviving one in the supplied order). Because the true
model only has to survive once, the false-alarm rate for data that really
follow one of the candidates stays below ``alpha`` (under independent
Gaussian noise; see ``examples/benchmark_unknown.py`` for measured rates).

Limits: the tests need independent, roughly homoscedastic noise; correlated
noise or calibration errors are reported as misfit just like a missing
physical effect. A rejected data set says "none of these models fit", not
what the true flow is. With ``--nn`` only the shortlisted candidates are
fitted, so the statement then covers only those.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy import stats

from .fitting import FitResult

__all__ = ["Verdict", "CandidateAssessment", "UnknownFlowReport", "detect_unknown"]

_DEGREES = (2, 4, 8)


class Verdict(str, Enum):
    KNOWN = "KNOWN"
    APPROXIMATE = "APPROXIMATE"
    UNKNOWN = "UNKNOWN"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class CandidateAssessment:
    case: str
    k: int
    p_structure: float
    p_runs: float
    p_chi2: float | None
    p_value: float  # combined (Bonferroni over the tests that were run)
    systematic_rms: float  # fraction of peak velocity
    rejected: bool


@dataclass(frozen=True)
class UnknownFlowReport:
    verdict: Verdict
    alpha: float
    tolerance: float
    n: int
    candidates: tuple[CandidateAssessment, ...]
    best: str | None  # surviving / least-misfitting candidate

    @property
    def is_unknown(self) -> bool:
        return self.verdict is Verdict.UNKNOWN

    @property
    def message(self) -> str:
        c = {a.case: a for a in self.candidates}.get(self.best) if self.best else None
        if self.verdict is Verdict.INSUFFICIENT_DATA:
            return f"Model adequacy: cannot be assessed with only {self.n} points (need at least {_MIN_POINTS})."
        if self.verdict is Verdict.KNOWN:
            return (f"Model adequacy: KNOWN - {self.best} is compatible with the noise "
                    f"(p = {c.p_value:.3g}, alpha = {self.alpha}).")
        if self.verdict is Verdict.APPROXIMATE:
            return (f"Model adequacy: APPROXIMATE - no candidate is statistically adequate, but the best "
                    f"({self.best}) deviates by only {100 * c.systematic_rms:.2g} % of the peak velocity.")
        return (f"Model adequacy: UNKNOWN FLOW - none of the {len(self.candidates)} tested candidates "
                f"describes the data (best: {self.best}, systematic error {100 * c.systematic_rms:.2g} % of the "
                f"peak velocity, p = {c.p_value:.2g}). Do not rely on the ranking; inspect the data and "
                f"consider a model outside the library.")

    def table(self) -> str:
        rows = [f"{'candidate':<20}{'p(struct)':>10}{'p(runs)':>9}{'p(chi2)':>9}{'p':>9}{'syst.%':>8}  verdict"]
        for a in self.candidates:
            chi = "-" if a.p_chi2 is None else f"{a.p_chi2:.2g}"
            rows.append(f"{a.case:<20}{a.p_structure:>10.2g}{a.p_runs:>9.2g}{chi:>9}{a.p_value:>9.2g}"
                        f"{100 * a.systematic_rms:>8.2f}  {'rejected' if a.rejected else 'ok'}")
        return "\n".join(rows)


_MIN_POINTS = 15


def _cheb_design(xi: np.ndarray, degree: int) -> np.ndarray:
    return np.polynomial.chebyshev.chebvander(2.0 * xi - 1.0, degree)


def _structure_test(r: np.ndarray, xi: np.ndarray) -> tuple[float, np.ndarray]:
    """Bonferroni-corrected F-test of residuals on Chebyshev polynomials."""
    n = r.size
    rss0 = float(r @ r)
    best_p, best_fit, tested = 1.0, np.zeros_like(r), 0
    for d in _DEGREES:
        if n - d - 1 < 8:
            continue
        design = _cheb_design(xi, d)
        coef, *_ = np.linalg.lstsq(design, r, rcond=None)
        fit = design @ coef
        rss1 = float(np.sum((r - fit) ** 2))
        tested += 1
        if rss1 <= 0.0:
            p = 0.0
        else:
            f = ((rss0 - rss1) / (d + 1)) / (rss1 / (n - d - 1))
            p = float(stats.f.sf(max(f, 0.0), d + 1, n - d - 1))
        if p < best_p or tested == 1:
            best_p, best_fit = p, fit
    if tested == 0:
        return 1.0, np.zeros_like(r)
    return min(1.0, tested * best_p), best_fit


def _runs_test(r: np.ndarray) -> float:
    s = np.sign(r[r != 0.0])
    n1, n2 = int(np.sum(s > 0)), int(np.sum(s < 0))
    if n1 < 5 or n2 < 5:
        return 1.0
    runs = 1 + int(np.sum(s[1:] != s[:-1]))
    n = n1 + n2
    mu = 2.0 * n1 * n2 / n + 1.0
    var = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n) / (n**2 * (n - 1.0))
    if var <= 0:
        return 1.0
    return float(stats.norm.cdf((runs - mu) / np.sqrt(var)))  # few runs -> small p


def _assess(result: FitResult, x, u, noise_std, alpha, scale) -> CandidateAssessment:
    xs = np.asarray(x, dtype=float)
    order = np.argsort(xs)
    xs, us = xs[order], np.asarray(u, dtype=float)[order]
    xi = (xs - xs[0]) / (xs[-1] - xs[0])
    r = us - result.predict(xs)
    p_struct, smooth = _structure_test(r, xi)
    p_runs = _runs_test(r)
    p_chi = None
    if noise_std is not None:
        dof = max(r.size - result.k, 1)
        p_chi = float(stats.chi2.sf(float(r @ r) / noise_std**2, dof))
    ps = [p_struct, p_runs] + ([p_chi] if p_chi is not None else [])
    p = min(1.0, len(ps) * min(ps))
    syst = float(np.sqrt(np.mean(smooth**2)))
    if noise_std is not None:
        syst = max(syst, float(np.sqrt(max(np.mean(r**2) - noise_std**2, 0.0))))
    return CandidateAssessment(result.case.name, result.k, p_struct, p_runs, p_chi, p,
                               syst / scale, p < alpha)


def detect_unknown(
    ranked: list[FitResult],
    x,
    u,
    *,
    alpha: float = 0.01,
    tolerance: float = 0.02,
    noise_std: float | None = None,
) -> UnknownFlowReport:
    """Decide whether any of the fitted candidates is adequate for the data.

    ``ranked`` is the list returned by ``rank_cases`` (all candidates should be
    included for a statement about the whole library). ``tolerance`` is the
    systematic error (fraction of the peak velocity) below which a
    statistically rejected model is still called ``APPROXIMATE``.
    ``noise_std`` (velocity units) enables the chi-square test.
    """
    if not ranked:
        raise ValueError("ranked must contain at least one fit result")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if tolerance < 0.0:
        raise ValueError("tolerance must be non-negative")
    if noise_std is not None and (not np.isfinite(noise_std) or noise_std <= 0):
        raise ValueError("noise_std must be finite and positive")
    u_arr = np.asarray(u, dtype=float).ravel()
    n = u_arr.size
    scale = float(np.max(np.abs(u_arr)))
    if n < _MIN_POINTS:
        return UnknownFlowReport(Verdict.INSUFFICIENT_DATA, alpha, tolerance, n, (), None)
    cands = tuple(_assess(r, x, u_arr, noise_std, alpha, scale) for r in ranked)
    ok = [c for c in cands if not c.rejected]
    if ok:
        return UnknownFlowReport(Verdict.KNOWN, alpha, tolerance, n, cands, ok[0].case)
    best = min(cands, key=lambda c: c.systematic_rms)
    verdict = Verdict.APPROXIMATE if best.systematic_rms <= tolerance else Verdict.UNKNOWN
    return UnknownFlowReport(verdict, alpha, tolerance, n, cands, best.case)
