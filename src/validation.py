"""Non-destructive quality checks for measured velocity profiles.

These checks flag common input problems. They do not prove that measurements
are experimentally valid and never silently sort, remove, or alter data.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

__all__ = ["DataQualityReport", "validate_measurements"]


@dataclass(frozen=True)
class DataQualityReport:
    n: int
    unique_positions: int
    monotonic_positions: bool
    spacing_cv: float
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.n >= 3 and self.unique_positions == self.n

    def summary(self) -> str:
        status = "PASS" if self.ok else "CHECK"
        lines = [
            f"Input quality: {status} ({self.n} points)",
            f"  unique positions: {self.unique_positions}/{self.n}",
            f"  positions strictly monotonic: {'yes' if self.monotonic_positions else 'no'}",
            f"  spacing coefficient of variation: {self.spacing_cv:.3f}",
        ]
        lines.extend(f"  warning: {w}" for w in self.warnings)
        if not self.warnings:
            lines.append("  no basic input issues detected")
        return "\n".join(lines)


def validate_measurements(x, u) -> DataQualityReport:
    """Check finite values, duplicate positions, spacing and possible outliers."""
    x = np.asarray(x, dtype=float).ravel()
    u = np.asarray(u, dtype=float).ravel()
    if x.size != u.size:
        raise ValueError("x and u must have equal lengths")
    if x.size < 3:
        raise ValueError("at least 3 measurement points are required")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(u))):
        raise ValueError("measurement positions and velocities must be finite")
    unique = int(np.unique(x).size)
    dx = np.diff(x)
    monotonic = bool(np.all(dx > 0) or np.all(dx < 0))
    gaps = np.diff(np.sort(x))
    mean_gap = float(np.mean(gaps)) if gaps.size else 0.0
    spacing_cv = float(np.std(gaps) / mean_gap) if mean_gap > 0 else float("inf")
    warnings = []
    if unique != x.size:
        warnings.append("duplicate measurement positions detected")
    if not monotonic:
        warnings.append("positions are not strictly monotonic; inspect ordering and duplicates")
    if spacing_cv > 1.0:
        warnings.append("measurement spacing is highly non-uniform")
    # Local outlier check: deviation from the linear interpolation of the two neighbours
    # (profile shape itself, e.g. a wide velocity range, must not trigger it).
    order = np.argsort(x)
    xs, us = x[order], u[order]
    if xs.size >= 5 and np.all(np.diff(xs) > 0):
        w = (xs[2:] - xs[1:-1]) / (xs[2:] - xs[:-2])
        dev = us[1:-1] - (w * us[:-2] + (1.0 - w) * us[2:])
        scale = 1.4826 * float(np.median(np.abs(dev - np.median(dev))))
        floor = 0.03 * float(np.ptp(us))
        big = (np.abs(dev) > 8.0 * scale) & (np.abs(dev) > floor)
        # a spike pulls both neighbours the opposite way; a steep wall layer does not
        spike = np.zeros_like(big)
        for i in np.flatnonzero(big):
            nb = [dev[j] for j in (i - 1, i + 1) if 0 <= j < dev.size]
            spike[i] = bool(nb) and all(v * dev[i] < 0 and abs(v) > 0.2 * abs(dev[i]) for v in nb)
        if scale > 0 and np.any(spike):
            warnings.append("possible velocity outlier detected; inspect before fitting")
    if float(np.ptp(u)) <= 1e-12 * max(float(np.max(np.abs(u))), 1.0):
        warnings.append("velocity profile is nearly constant; parameters may be poorly identifiable")
    return DataQualityReport(
        n=int(x.size), unique_positions=unique,
        monotonic_positions=monotonic, spacing_cv=spacing_cv,
        warnings=tuple(warnings),
    )
