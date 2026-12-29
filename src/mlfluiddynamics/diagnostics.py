"""Residual diagnostics for fitted velocity profiles.

These diagnostics complement BIC: BIC ranks the supplied candidates but
cannot establish that any candidate is an adequate description of the data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fitting import FitResult


@dataclass(frozen=True)
class ResidualDiagnostics:
    """Descriptive residual checks; no single metric proves model validity."""

    n: int
    rmse: float
    residual_mean: float
    residual_std: float
    max_abs_residual: float
    lag1_correlation: float
    standardized_max_abs: float | None
    warnings: tuple[str, ...]


def diagnose(result: FitResult, x, u, *, noise_std: float | None = None) -> ResidualDiagnostics:
    """Check residual scale, bias, serial structure and optional noise consistency.

    ``noise_std`` is the known/independently estimated standard deviation in
    velocity units. It is not estimated from the same residuals.
    """
    x = np.asarray(x, dtype=float).ravel()
    u = np.asarray(u, dtype=float).ravel()
    if x.size != u.size or x.size < 3:
        raise ValueError("x and u must have equal lengths and at least 3 points")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(u))):
        raise ValueError("x and u must contain only finite values")
    if np.unique(x).size != x.size:
        raise ValueError("x positions must be unique")
    if noise_std is not None and (not np.isfinite(noise_std) or noise_std <= 0):
        raise ValueError("noise_std must be finite and positive")

    order = np.argsort(x)
    residual = u[order] - result.predict(x[order])
    centered = residual - residual.mean()
    denom = np.linalg.norm(centered[:-1]) * np.linalg.norm(centered[1:])
    lag1 = float(np.dot(centered[:-1], centered[1:]) / denom) if denom else 0.0
    rmse = float(np.sqrt(np.mean(residual**2)))
    std = float(np.std(residual, ddof=1))
    max_abs = float(np.max(np.abs(residual)))
    standardized = max_abs / noise_std if noise_std is not None else None

    warnings = []
    scale = max(float(np.max(np.abs(u))), np.finfo(float).eps)
    if abs(float(np.mean(residual))) > 0.1 * scale:
        warnings.append("residuals show a substantial mean bias")
    if abs(lag1) > 0.5:
        warnings.append("residuals show strong lag-1 correlation; model mismatch or correlated noise is possible")
    if standardized is not None and standardized > 3.5:
        warnings.append("at least one residual exceeds 3.5 times the supplied noise standard deviation")
    if result.r2 < 0.9:
        warnings.append("R-squared is below 0.9; inspect fit quality and model adequacy")
    return ResidualDiagnostics(
        n=int(x.size), rmse=rmse, residual_mean=float(np.mean(residual)),
        residual_std=std, max_abs_residual=max_abs, lag1_correlation=lag1,
        standardized_max_abs=None if standardized is None else float(standardized),
        warnings=tuple(warnings),
    )
