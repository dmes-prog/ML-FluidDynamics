"""Statistical calibration of the adequacy test of :mod:`mlfluiddynamics.unknown`.

* :func:`detect_residual_correlation` - are neighbouring residuals correlated?
* :func:`parametric_bootstrap` - p-value of the adequacy test from refitted synthetic data
  instead of the textbook F and normal distributions.
* :func:`detect_unknown_bootstrap` - the verdict of :func:`~mlfluiddynamics.unknown.detect_unknown`
  based on bootstrap p-values, for an assumed ``rho``.
* :func:`rho_sensitivity` - that verdict for several assumed values of ``rho``.
* :func:`calibration_report` - false-alarm and detection rates with confidence intervals.

Correlated noise is modelled as a stationary AR(1) process along the sorted measurement
positions: ``rho`` is the correlation between *neighbouring points*, independent of their
distance. ``rho`` must come from knowledge of the measurement. It is deliberately not
estimated from the residuals, because a wrong flow model also produces correlated residuals
and would then be explained away as noise.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .cases import FlowCase, get_case
from .fitting import FitResult, rank_cases
from .unknown import CandidateAssessment, UnknownFlowReport, Verdict, detect_unknown

__all__ = [
    "CorrelationResult", "BootstrapResult", "CalibrationRow", "CalibrationReport",
    "ar1_noise", "wilson_interval", "detect_residual_correlation", "parametric_bootstrap",
    "calibration_report", "BootstrapUnknownReport", "detect_unknown_bootstrap", "rho_sensitivity",
    "format_sensitivity",
]


def ar1_noise(rng: np.random.Generator, n: int, rho: float) -> np.ndarray:
    """Unit-variance AR(1) noise."""
    if not -1.0 < rho < 1.0:
        raise ValueError("rho must be in (-1, 1)")
    e = rng.standard_normal(n)
    for i in range(1, n):
        e[i] = rho * e[i - 1] + np.sqrt(1.0 - rho**2) * e[i]
    return e


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("need 0 <= successes <= total and total > 0")
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * np.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


@dataclass(frozen=True)
class CorrelationResult:
    lag1: float
    p_value: float  # one-sided, for positive correlation
    alpha: float

    @property
    def correlated(self) -> bool:
        return self.p_value <= self.alpha

    @property
    def message(self) -> str:
        head = f"lag-1 residual correlation {self.lag1:.2f} (p = {self.p_value:.3g})"
        if self.correlated:
            return head + ": residuals are correlated (measurement errors or model error)."
        return head + ": no correlation detected (this does not prove independent noise)."


def detect_residual_correlation(fit: FitResult, x, u, *, alpha: float = 0.05,
                                n_sim: int = 1999, seed: int = 0) -> CorrelationResult:
    """Test neighbouring residuals for positive correlation.

    Fitting removes part of the noise and by itself makes residuals negatively correlated.
    The reference distribution therefore comes from white noise projected onto the residual
    space of the fit (linearised at the fitted parameters).
    """
    x = np.asarray(x, dtype=float).ravel()
    u = np.asarray(u, dtype=float).ravel()
    order = np.argsort(x)
    x, u = x[order], u[order]
    r = u - fit.predict(x)
    if r.size < 8:
        raise ValueError("at least 8 points are required")

    def statistic(res):
        return np.sum(res[1:] * res[:-1], axis=0) / np.sum(res**2, axis=0)

    if not np.any(r):
        return CorrelationResult(0.0, 1.0, alpha)
    xi = np.clip(fit.norm.to_xi(x), 0.0, 1.0)
    p0 = np.asarray(fit.normalized_params, dtype=float)
    columns = []
    for i in range(p0.size):
        h = 1e-6 * max(1.0, abs(p0[i]))
        hi, lo = p0.copy(), p0.copy()
        hi[i] = min(p0[i] + h, fit.case.upper[i])
        lo[i] = max(p0[i] - h, fit.case.lower[i])
        columns.append((fit.case.evaluate(xi, hi) - fit.case.evaluate(xi, lo)) / (hi[i] - lo[i]))
    q, s, _ = np.linalg.svd(np.column_stack(columns), full_matrices=False)
    q = q[:, s > 1e-8 * s.max()]
    e = np.random.default_rng(seed).standard_normal((r.size, n_sim))
    e -= q @ (q.T @ e)
    observed = float(statistic(r))
    p = (1 + int(np.sum(statistic(e) >= observed))) / (n_sim + 1)
    return CorrelationResult(observed, float(p), alpha)


@dataclass(frozen=True)
class BootstrapResult:
    case: str
    p_value: float  # calibrated
    p_classic: float  # p-value of detect_unknown for the same data
    rho: float
    n_boot: int
    alpha: float

    @property
    def rejected(self) -> bool:
        return self.p_value <= self.alpha


def parametric_bootstrap(x, u, case: FlowCase | str, *, rho: float = 0.0, n_boot: int = 199,
                         alpha: float = 0.05, seed: int = 0, domain=None) -> BootstrapResult:
    """Calibrated p-value for "this case plus AR(1) Gaussian noise describes the data".

    Data sets are simulated from the fitted model, **refitted**, and tested like the
    measurements. The p-value is the share that looks at least as bad as the measurements.
    The test statistics do not depend on the noise level, so it need not be known.
    The smallest possible p-value is ``1 / (n_boot + 1)``.
    """
    case = get_case(case) if isinstance(case, str) else case
    x = np.asarray(x, dtype=float).ravel()
    u = np.asarray(u, dtype=float).ravel()
    if x.size < 15:
        raise ValueError("at least 15 points are required (as for detect_unknown)")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if n_boot < 1 or 1.0 / (n_boot + 1) > alpha:
        raise ValueError("n_boot is too small to reject at this alpha")
    order = np.argsort(x)
    x, u = x[order], u[order]

    def classic_p(values):
        ranked = rank_cases(x, values, cases=[case], domain=domain)
        return ranked[0], detect_unknown(ranked, x, values).candidates[0].p_value

    fit, observed = classic_p(u)
    model = fit.predict(x)
    sigma = float(np.sqrt(np.sum((u - model) ** 2) / max(x.size - fit.k, 1)))
    sigma = max(sigma, 1e-12 * float(np.abs(u).max()))
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(n_boot):
        sample = model + sigma * ar1_noise(rng, x.size, rho)
        try:
            extreme += classic_p(sample)[1] <= observed
        except RuntimeError:  # refit failed: count against rejection
            extreme += 1
    return BootstrapResult(case.name, (1 + extreme) / (n_boot + 1), float(observed), rho, n_boot, alpha)


@dataclass(frozen=True)
class BootstrapUnknownReport(UnknownFlowReport):
    """Like :class:`UnknownFlowReport`, but ``p_value`` and ``rejected`` come from the bootstrap.

    The single test results (``p_structure``, ``p_runs``) of the candidates remain the
    classic, uncalibrated ones.
    """

    rho: float = 0.0
    n_boot: int = 0

    @property
    def message(self) -> str:
        head = f"Bootstrap adequacy (assumed rho = {self.rho:g}, {self.n_boot} samples): "
        if self.verdict is Verdict.INSUFFICIENT_DATA:
            return head + f"cannot be assessed with only {self.n} points."
        c = {a.case: a for a in self.candidates}[self.best]
        if self.verdict is Verdict.KNOWN:
            return head + f"KNOWN - {self.best} is not rejected (p = {c.p_value:.3g}, alpha = {self.alpha})."
        error = f"{100 * c.systematic_rms:.2g} % of the peak velocity"
        if self.verdict is Verdict.APPROXIMATE:
            return head + f"APPROXIMATE - all candidates rejected, {self.best} deviates by only {error}."
        return head + (f"UNKNOWN FLOW - all {len(self.candidates)} candidates rejected "
                       f"(best: {self.best}, systematic error {error}).")

    def table(self) -> str:
        rows = [f"{'candidate':<20}{'p(boot)':>9}{'syst.%':>8}  verdict"]
        rows += [f"{a.case:<20}{a.p_value:>9.3g}{100 * a.systematic_rms:>8.2f}  "
                 f"{'rejected' if a.rejected else 'ok'}" for a in self.candidates]
        return "\n".join(rows)


def detect_unknown_bootstrap(ranked: list[FitResult], x, u, *, rho: float = 0.0, n_boot: int = 199,
                             alpha: float = 0.01, tolerance: float = 0.02, seed: int = 0,
                             domain=None) -> BootstrapUnknownReport:
    """:func:`~mlfluiddynamics.unknown.detect_unknown` with bootstrap p-values.

    ``rho`` is an assumption about the measurement noise (see the module docstring), it is
    not estimated. Every candidate is refitted ``n_boot`` times, so this is far slower than
    the classic test. ``domain`` must be the one used to compute ``ranked``.
    A candidate is rejected if its bootstrap p-value is at most ``alpha``.
    """
    if not -1.0 < rho < 1.0:
        raise ValueError("rho must be in (-1, 1)")
    # validates ranked, alpha and tolerance and provides the systematic errors
    classic = detect_unknown(ranked, x, u, alpha=alpha, tolerance=tolerance)
    if classic.verdict is Verdict.INSUFFICIENT_DATA:
        return BootstrapUnknownReport(classic.verdict, alpha, tolerance, classic.n, (), None, rho, n_boot)
    candidates = []
    for result, old in zip(ranked, classic.candidates):
        boot = parametric_bootstrap(x, u, result.case, rho=rho, n_boot=n_boot, alpha=alpha,
                                    seed=seed, domain=domain)
        candidates.append(replace(old, p_value=boot.p_value, rejected=boot.rejected))
    surviving = [c for c in candidates if not c.rejected]
    if surviving:
        verdict, best = Verdict.KNOWN, surviving[0].case
    else:
        closest = min(candidates, key=lambda c: c.systematic_rms)
        best = closest.case
        verdict = Verdict.APPROXIMATE if closest.systematic_rms <= tolerance else Verdict.UNKNOWN
    return BootstrapUnknownReport(verdict, alpha, tolerance, classic.n, tuple(candidates), best, rho, n_boot)


def rho_sensitivity(ranked: list[FitResult], x, u, *, rhos=(0.0, 0.3, 0.6),
                    **kwargs) -> tuple[BootstrapUnknownReport, ...]:
    """:func:`detect_unknown_bootstrap` for several assumed correlations."""
    rhos = tuple(float(r) for r in rhos)
    if not rhos or not all(-1.0 < r < 1.0 for r in rhos):
        raise ValueError("rhos must be a non-empty sequence of values in (-1, 1)")
    return tuple(detect_unknown_bootstrap(ranked, x, u, rho=r, **kwargs) for r in rhos)


def format_sensitivity(reports) -> str:
    """One line per assumed ``rho`` and a note if the verdict depends on it."""
    lines = [report.message for report in reports]
    if len(reports) > 1:
        if len({report.verdict for report in reports}) > 1:
            lines.append("The verdict DEPENDS on the assumed noise correlation. Determine rho from "
                         "repeated or noise-only measurements before relying on it.")
        else:
            lines.append("The verdict is the same for all assumed values of rho.")
    return "\n".join(lines)


@dataclass(frozen=True)
class CalibrationRow:
    kind: str  # "false alarm" or "detection"
    profile: str
    model: str
    points: int
    rho: float
    method: str  # "classic", "bootstrap" or "correlation flag"
    hits: int
    trials: int

    @property
    def rate(self) -> float:
        return self.hits / self.trials

    @property
    def interval(self) -> tuple[float, float]:
        return wilson_interval(self.hits, self.trials)


@dataclass(frozen=True)
class CalibrationReport:
    rows: tuple[CalibrationRow, ...]
    alpha: float
    noise: float
    trials: int
    n_boot: int
    seed: int

    def table(self) -> str:
        """Markdown table; rates with 95 % Wilson intervals."""
        methods = ("classic", "bootstrap", "correlation flag")
        cells: dict[tuple, dict[str, str]] = {}
        for row in self.rows:
            key = (row.kind, row.profile, row.model, row.points, row.rho)
            lo, hi = row.interval
            cells.setdefault(key, {})[row.method] = f"{100 * row.rate:.0f} % ({100 * lo:.0f}-{100 * hi:.0f})"
        lines = ["| Kind | Data | Fitted model | Points | rho | " + " | ".join(methods) + " |",
                 "|---|---|---|---:|---:|" + "---:|" * len(methods)]
        for (kind, profile, model, points, rho), values in cells.items():
            lines.append(f"| {kind} | {profile} | {model} | {points} | {rho} | "
                         + " | ".join(values.get(m, "-") for m in methods) + " |")
        return "\n".join(lines)


def calibration_report(models: dict[str, tuple], *, outside: dict | None = None,
                       points=(15, 40), rhos=(0.0, 0.3, 0.6), trials: int = 300,
                       n_boot: int = 99, alpha: float = 0.05, noise: float = 0.02,
                       seed: int = 5, progress: bool = False) -> CalibrationReport:
    """Compare the classic and the bootstrap test on synthetic data.

    Parameters
    ----------
    models : ``{case name: true parameters}``. False alarms: data from the model, tested with
        the model. The bootstrap is given the true ``rho``.
    outside : ``{label: function of xi}`` profiles not described by the models. Detection:
        share rejected by each model, with independent noise.
    noise : noise standard deviation as a fraction of the peak velocity.
    """
    jobs = [("false alarm", name, name, params, n, rho)
            for name, params in models.items() for n in points for rho in rhos]
    jobs += [("detection", label, name, func, n, 0.0)
             for label, func in (outside or {}).items() for name in models for n in points]
    rows = []
    for index, (kind, label, model, truth, n, rho) in enumerate(jobs):
        x = np.linspace(0.0, 1.0, n)
        clean = get_case(model).evaluate(x, truth) if kind == "false alarm" else truth(x)
        sigma = noise * np.abs(clean).max()
        rng = np.random.default_rng([seed, index])
        hits = {"classic": 0, "bootstrap": 0, "correlation flag": 0}
        for trial in range(trials):
            u = clean + sigma * ar1_noise(rng, n, rho)
            result = parametric_bootstrap(x, u, model, rho=rho, n_boot=n_boot, alpha=alpha,
                                          seed=int(rng.integers(2**32)))
            hits["classic"] += result.p_classic < alpha
            hits["bootstrap"] += result.rejected
            if kind == "false alarm":
                fit = rank_cases(x, u, cases=[get_case(model)])[0]
                flag = detect_residual_correlation(fit, x, u, alpha=alpha, n_sim=999, seed=trial)
                hits["correlation flag"] += flag.correlated
        if kind == "detection":
            del hits["correlation flag"]
        rows += [CalibrationRow(kind, label, model, n, rho, method, int(h), trials)
                 for method, h in hits.items()]
        if progress:
            print(f"{index + 1}/{len(jobs)} done", flush=True)
    return CalibrationReport(tuple(rows), alpha, noise, trials, n_boot, seed)
