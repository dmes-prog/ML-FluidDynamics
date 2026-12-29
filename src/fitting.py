"""Assign measured points to the best-matching analytical flow profile.

The assignment is a classical model-selection problem: every case is fitted
to the data by non-linear least squares and the cases are ranked with the
Bayesian information criterion (BIC), which automatically penalises cases
with more free parameters.

Flow domain: pass ``domain=(x0, x1)`` with the positions of its two ends (e.g.
both walls of a channel, or the pipe axis and the wall). Without it the first
and last measurement position are taken to be the ends.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import least_squares

from .cases import FlowCase, list_cases

__all__ = ["Normalization", "FitResult", "prepare", "fit_case", "rank_cases", "identify", "format_ranking"]

_SIGMA2_FLOOR = 1e-8  # (1e-4 of the peak velocity)^2, keeps BIC finite for exact data


@dataclass(frozen=True)
class Normalization:
    """Maps physical coordinates/velocities to the normalised fitting space."""

    x0: float
    x1: float
    scale: float

    def to_xi(self, x) -> np.ndarray:
        return (np.asarray(x, dtype=float) - self.x0) / (self.x1 - self.x0)


@dataclass(frozen=True)
class FitResult:
    """Outcome of fitting one case to the data."""

    case: FlowCase
    params: dict[str, float]  # in physical units
    rmse: float  # physical units
    r2: float
    n: int
    k: int
    aic: float
    bic: float
    norm: Normalization
    normalized_params: tuple[float, ...]
    weight: float = 0.0  # BIC weight, sums to 1 over a ranking
    # covariance of the normalised parameters (linearised least squares, white Gaussian noise)
    cov: np.ndarray | None = field(default=None, compare=False, repr=False)
    # combined network x BIC score (see FlowNet.identify); NaN if not computed
    score: float = float("nan")

    def identifiability_warnings(self) -> list[str]:
        """Warn if the data do not pin down the fitted parameters.

        Uses the linearised covariance at the solution, so it can miss a second, distant
        parameter set that describes the data equally well.
        """
        if self.cov is None or not np.all(np.isfinite(self.cov)):
            return [f"{self.case.name}: parameter uncertainties could not be estimated"]
        std = np.sqrt(np.clip(np.diag(self.cov), 0.0, None))
        relative = std / np.maximum(np.abs(self.normalized_params), 1.0)
        corr = 0.0
        if std.size > 1 and np.all(std > 0):
            matrix = np.abs(self.cov / np.outer(std, std))
            np.fill_diagonal(matrix, 0.0)
            corr = float(matrix.max())
        if relative.max() <= 0.2 and not (corr > 0.99 and relative.max() > 0.05):
            return []
        names = ", ".join(n for n, r in zip(self.case.param_names, relative) if r > 0.05)
        return [f"{self.case.name}: parameters poorly identifiable ({names}; max. correlation "
                f"{corr:.3f}). A good fit does not mean the values are right."]

    def predict(self, x) -> np.ndarray:
        """Evaluate the fitted profile at physical positions ``x``."""
        xi = self.norm.to_xi(x)
        return self.case.evaluate(xi, self.normalized_params) * self.norm.scale


def prepare(x, u, domain=None):
    """Validate, sort and normalise raw measurements.

    Returns ``xi, uhat, norm`` with ``xi`` in [0, 1] and ``uhat`` scaled so
    that its largest-magnitude value is +1. ``domain`` gives the positions
    ``(x0, x1)`` of the domain ends; all measurements must lie inside it.
    """
    x = np.asarray(x, dtype=float).ravel()
    u = np.asarray(u, dtype=float).ravel()
    if x.shape != u.shape:
        raise ValueError(f"x and u must have the same length, got {x.size} and {u.size}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(u))):
        raise ValueError("x and u must not contain NaN or infinite values")
    if x.size < 5:
        raise ValueError("at least 5 measurement points are required")
    order = np.argsort(x)
    x, u = x[order], u[order]
    if x[-1] - x[0] <= 0.0:
        raise ValueError("measurement positions must span a non-zero range")
    scale = float(u[np.argmax(np.abs(u))])
    if scale == 0.0:
        raise ValueError("all velocities are zero; nothing to identify")
    x0, x1 = float(x[0]), float(x[-1])
    if domain is not None:
        x0, x1 = (float(v) for v in domain)
        if not (np.isfinite(x0) and np.isfinite(x1) and x1 > x0):
            raise ValueError("domain must be two finite positions (x0, x1) with x1 > x0")
        tol = 1e-9 * (x1 - x0)
        if x[0] < x0 - tol or x[-1] > x1 + tol:
            raise ValueError(f"measurement positions must lie inside the domain [{x0}, {x1}]")
    norm = Normalization(x0, x1, scale)
    return np.clip(norm.to_xi(x), 0.0, 1.0), u / scale, norm


def fit_case(case: FlowCase, xi, uhat, norm: Normalization, starts=None) -> FitResult | None:
    """Fit one case with multiple starting points; ``None`` if every start fails.

    ``starts`` replaces the case's default starting points (normalised fit space).
    """
    best = None
    for p0 in case.starts if starts is None else starts:
        try:
            sol = least_squares(
                lambda p: case.func(xi, *p) - uhat,
                p0,
                bounds=(case.lower, case.upper),
                x_scale="jac",
            )
        except (ValueError, FloatingPointError):
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        return None

    n, k = xi.size, case.n_params
    rss = float(np.sum(best.fun**2))
    sigma2 = max(rss / n, _SIGMA2_FLOOR)
    bic = n * np.log(sigma2) + k * np.log(n)
    aic = n * np.log(sigma2) + 2 * k
    tss = float(np.sum((uhat - uhat.mean()) ** 2))
    r2 = 1.0 - rss / tss if tss > 0 else float("nan")

    dof = max(n - k, 1)
    s2 = max(rss / dof, _SIGMA2_FLOOR)
    try:
        cov = s2 * np.linalg.pinv(best.jac.T @ best.jac)
    except np.linalg.LinAlgError:
        cov = None

    physical = {
        name: float(val * norm.scale if name in case.amplitude_params else val)
        for name, val in zip(case.param_names, best.x)
    }
    return FitResult(
        case=case,
        params=physical,
        rmse=float(np.sqrt(rss / n) * abs(norm.scale)),
        r2=r2,
        n=n,
        k=k,
        aic=float(aic),
        bic=float(bic),
        norm=norm,
        normalized_params=tuple(float(v) for v in best.x),
        cov=cov,
    )


def rank_cases(x, u, cases=None, initial=None, multistart: bool = True, domain=None) -> list[FitResult]:
    """Fit all (or the given) cases and return them best-first by BIC.

    Parameters
    ----------
    initial : optional ``{case name: start values}`` in the normalised fit space (amplitudes relative
        to the peak velocity, e.g. from :meth:`mlfluiddynamics.nn.FlowNet.predict_start`). The guess is tried
        first for its case.
    multistart : if ``False``, a case with an initial guess is fitted from that single start only,
        which is faster but depends on the quality of the guess.
    domain : optional ``(x0, x1)`` positions of the flow domain ends; see :func:`prepare`.
    """
    xi, uhat, norm = prepare(x, u, domain)
    results = []
    for case in cases if cases is not None else list_cases():
        starts = None
        if initial and case.name in initial:
            guess = tuple(float(v) for v in initial[case.name])
            starts = (guess, *case.starts) if multistart else (guess,)
        res = fit_case(case, xi, uhat, norm, starts)
        if res is not None:
            results.append(res)
    if not results:
        raise RuntimeError("no flow case could be fitted to the data")
    results.sort(key=lambda r: r.bic)
    delta = np.array([r.bic for r in results]) - results[0].bic
    w = np.exp(-0.5 * delta)
    w /= w.sum()
    return [replace(r, weight=float(wi)) for r, wi in zip(results, w)]


def identify(x, u, cases=None, domain=None) -> FitResult:
    """Best-matching case for the measurements."""
    return rank_cases(x, u, cases, domain=domain)[0]


def format_ranking(results, top: int | None = None) -> str:
    """Plain-text table of a ranking (with a combined-score column if the results carry one)."""
    rows = results[:top] if top else results
    has_score = any(np.isfinite(r.score) for r in rows)
    score_col = f" {'score':>7}" if has_score else ""
    header = f"{'rank':>4}  {'case':<20} {'weight':>7}{score_col} {'RMSE':>10} {'R2':>7}  parameters"
    lines = [header, "-" * len(header)]
    for i, r in enumerate(rows, 1):
        params = ", ".join(f"{k}={v:.4g}" for k, v in r.params.items())
        score = f" {r.score:7.3f}" if has_score else ""
        lines.append(f"{i:>4}  {r.case.name:<20} {r.weight:7.3f}{score} {r.rmse:10.3e} {r.r2:7.4f}  {params}")
    return "\n".join(lines)
