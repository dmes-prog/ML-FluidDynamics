"""Engineering quantities derived from an identified flow profile.

Given the best-matching case from :func:`mlfluiddynamics.fitting.rank_cases`, this
module computes quantities an engineer actually needs - bulk velocity, flow
rate, wall shear, pressure gradient, Reynolds number - together with an
uncertainty obtained by propagating the fit covariance (Monte-Carlo, linearised
least-squares covariance, white Gaussian noise assumed).

Units follow the input data; the unit labels assume SI (m, m/s, Pa*s, kg/m^3).

Geometry conventions (``xi`` is the normalised measurement coordinate):

* ``channel``   - parallel plates / slit, ``xi = y / h``; flow rate per unit width.
* ``pipe_axis`` - circular pipe, ``xi = r / R`` (position 0 on the axis).
* ``pipe_wall`` - circular pipe, ``xi = (R - r) / R`` (position 0 at the wall).
* ``half_channel`` - one half of a symmetric slit, position 0 at the wall and the far end of the
  domain on the symmetry plane; flow rate per unit width of the *full* channel.

Each flow case only accepts the geometries its solution is valid for.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fitting import FitResult

__all__ = ["GEOMETRIES", "Quantity", "Evaluation", "evaluate"]

GEOMETRIES = ("channel", "half_channel", "pipe_axis", "pipe_wall")

# geometries each built-in case is valid for; cases not listed (user-defined) are not restricted
_ALLOWED = {
    "couette": ("channel",),
    "poiseuille_plane": ("channel",),
    "couette_poiseuille": ("channel", "half_channel"),
    "hagen_poiseuille": ("pipe_axis",),
    "stokes_first": ("channel",),
    "stokes_second": ("channel",),
    "blasius": ("channel",),
    "womersley": ("pipe_axis",),
    "laplace_dirichlet": ("channel",),
    "power_law": ("pipe_wall", "half_channel", "channel"),
}

_DEFAULT_GEOMETRY = {
    "hagen_poiseuille": "pipe_axis",
    "womersley": "pipe_axis",
    "power_law": "pipe_wall",
}
# wall positions (in xi) that are solid walls for each case
_WALLS = {
    "couette": (0.0, 1.0),
    "poiseuille_plane": (0.0, 1.0),
    "couette_poiseuille": (0.0, 1.0),
    "hagen_poiseuille": (1.0,),
    "womersley": (1.0,),
    "stokes_first": (0.0,),
    "stokes_second": (0.0,),
}
_NO_THROUGHFLOW = {"laplace_dirichlet", "stokes_first", "stokes_second"}
# parameter carrying the pressure-gradient amplitude: G = factor * mu * amplitude / length^2
_PRESSURE = {
    "poiseuille_plane": ("a", 2.0),
    "couette_poiseuille": ("b", 2.0),
    "hagen_poiseuille": ("a", 4.0),
}

_N_GRID = 2001  # odd, for Simpson integration
_XI = np.linspace(0.0, 1.0, _N_GRID)
_W = np.full(_N_GRID, 2.0)
_W[1::2] = 4.0
_W[0] = _W[-1] = 1.0
_W *= (1.0 / (_N_GRID - 1)) / 3.0

_STENCIL = np.array([-25.0, 48.0, -36.0, 16.0, -3.0]) / 12.0  # one-sided, 4th order


@dataclass(frozen=True)
class Quantity:
    name: str
    value: float
    std: float  # NaN if no uncertainty is available
    unit: str
    low: float = float("nan")  # 2.5 % quantile
    high: float = float("nan")  # 97.5 % quantile


@dataclass(frozen=True)
class Evaluation:
    case_name: str
    geometry: str
    quantities: dict[str, Quantity]
    notes: list[str] = field(default_factory=list)

    def __getitem__(self, name: str) -> Quantity:
        return self.quantities[name]

    def table(self) -> str:
        lines = [f"Derived quantities for '{self.case_name}' ({self.geometry})", ""]
        for q in self.quantities.values():
            unc = f" +/- {q.std:.2g}" if np.isfinite(q.std) else ""
            lines.append(f"  {q.name:<22} {q.value:>12.5g}{unc}  {q.unit}")
        for n in self.notes:
            lines.append(f"  note: {n}")
        return "\n".join(lines)


def _wall_gradient(func, xi_w: float, h: float = 1e-3) -> float:
    """d(func)/d(xi) at a wall, one-sided 4th-order stencil pointing into the domain."""
    if xi_w <= 0.5:
        return float(np.dot(_STENCIL, func(xi_w + h * np.arange(5))) / h)
    return float(-np.dot(_STENCIL, func(xi_w - h * np.arange(5))) / h)


def _samples(result: FitResult, n: int, seed: int) -> np.ndarray:
    """Row 0 is the point estimate, further rows are draws from a multivariate t distribution.

    The covariance already contains the *estimated* noise variance. With few degrees of freedom
    (n points - k parameters) that estimate is itself uncertain, so the draws are scaled by
    sqrt(dof / chi2_dof) (Student-t), which widens the intervals for small data sets and converges to
    the normal distribution for large ones.
    """
    p0 = np.asarray(result.normalized_params, dtype=float)
    cov = result.cov
    if n <= 0 or cov is None or not np.all(np.isfinite(cov)):
        return p0[None, :]
    w, v = np.linalg.eigh((cov + cov.T) / 2.0)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, p0.size))
    dof = max(result.n - result.k, 3)  # t has a finite variance only for dof > 2
    t_scale = np.sqrt(dof / rng.chisquare(dof, size=n))
    draws = p0 + ((z * np.sqrt(np.clip(w, 0.0, None))) @ v.T) * t_scale[:, None]
    draws = np.clip(draws, result.case.lower, result.case.upper)
    return np.vstack([p0, draws])


def _symmetry_mismatch(result: FitResult) -> float:
    """For Couette-Poiseuille the slope at xi = 1 is ``a - b``; 0 means symmetric.

    Returns ``|a - b|`` divided by the accepted tolerance, so values above 1 are not symmetric.
    """
    a, b = result.normalized_params
    tol = 0.05 * max(abs(a), abs(b))
    cov = result.cov
    if cov is not None and np.all(np.isfinite(cov)):
        tol = max(tol, 3.0 * float(np.sqrt(max(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1], 0.0))))
    return abs(a - b) / max(tol, 1e-12)


def evaluate(
    result: FitResult,
    *,
    geometry: str | None = None,
    viscosity: float | None = None,
    density: float | None = None,
    conduit_length: float | None = None,
    n_samples: int = 1000,
    seed: int = 0,
) -> Evaluation:
    """Derived quantities of a fitted profile with propagated uncertainty.

    Parameters
    ----------
    geometry : one of :data:`GEOMETRIES`; defaults per case. A geometry that does not fit the
        case raises ``ValueError``.
    viscosity : dynamic viscosity mu; enables wall shear stress and pressure gradient.
    density : fluid density rho; together with ``viscosity`` enables the Reynolds number.
    conduit_length : length over which the pressure drop is reported.
    n_samples : Monte-Carlo draws for the uncertainty (0 disables it).
    """
    if n_samples < 0:
        raise ValueError("n_samples must be non-negative")
    if viscosity is not None and (not np.isfinite(viscosity) or viscosity <= 0):
        raise ValueError("viscosity must be a finite positive value")
    if density is not None and (not np.isfinite(density) or density <= 0):
        raise ValueError("density must be a finite positive value")
    if conduit_length is not None and (not np.isfinite(conduit_length) or conduit_length <= 0):
        raise ValueError("conduit_length must be a finite positive value")

    case, norm = result.case, result.norm
    geometry = geometry or _DEFAULT_GEOMETRY.get(case.name, "channel")
    if geometry not in GEOMETRIES:
        raise ValueError(f"geometry must be one of {GEOMETRIES}, got {geometry!r}")
    allowed = _ALLOWED.get(case.name, GEOMETRIES)
    if geometry not in allowed:
        raise ValueError(
            f"geometry {geometry!r} is not valid for case '{case.name}'; allowed: {', '.join(allowed)}"
        )
    length = norm.x1 - norm.x0
    scale = norm.scale
    notes: list[str] = list(result.identifiability_warnings())
    if case.name == "couette_poiseuille":
        symmetric = _symmetry_mismatch(result) <= 1.0
        if geometry == "half_channel" and not symmetric:
            raise ValueError("half_channel needs a profile with zero slope at the far end of the domain")
        if geometry == "channel" and symmetric:
            notes.append("the slope is zero at the far end of the domain; if that is a symmetry plane, "
                         "use geometry 'half_channel'")

    def profile(p, xi):
        return case.func(xi, *p) * scale

    defs: list[tuple[str, str, object]] = []

    if case.name in _NO_THROUGHFLOW:
        notes.append("not a through-flow profile: bulk velocity and flow rate are not reported")
    else:
        weight = {"channel": 1.0, "half_channel": 1.0, "pipe_axis": 2.0 * _XI,
                  "pipe_wall": 2.0 * (1.0 - _XI)}[geometry]

        def mean_velocity(p):
            return float(np.dot(_W, profile(p, _XI) * weight))

        per_width = geometry in ("channel", "half_channel")
        area = {"channel": length, "half_channel": 2.0 * length}.get(geometry, np.pi * length**2)
        defs.append(("mean_velocity", "m/s", mean_velocity))
        defs.append(("flow_rate", "m^2/s per unit width" if per_width else "m^3/s",
                     lambda p: mean_velocity(p) * area))

    if case.name in _WALLS:
        walls = (0.0,) if geometry == "half_channel" else _WALLS[case.name]
        for i, xi_w in enumerate(walls):
            def shear_rate(p, xi_w=xi_w):
                return abs(_wall_gradient(lambda x: case.func(x, *p), xi_w) * scale / length)

            defs.append((f"wall_shear_rate_{i}", "1/s", shear_rate))
            if viscosity is not None:
                defs.append((f"wall_shear_stress_{i}", "Pa",
                             lambda p, f=shear_rate: viscosity * f(p)))
    elif case.name == "power_law":
        notes.append("power law has an infinite wall gradient; wall shear is not reported "
                     "(use a friction-velocity correlation instead)")
    if viscosity is None and case.name in _WALLS:
        notes.append("pass viscosity to obtain wall shear stress")

    if case.name in _PRESSURE and viscosity is not None:
        pname, factor = _PRESSURE[case.name]
        idx = case.param_names.index(pname)

        def gradient(p):
            return factor * viscosity * p[idx] * scale / length**2

        defs.append(("pressure_gradient", "Pa/m (-dp/dx)", gradient))
        if conduit_length is not None:
            defs.append(("pressure_drop", "Pa", lambda p: gradient(p) * conduit_length))
    elif case.name in _PRESSURE:
        notes.append("pass viscosity to obtain the pressure gradient")

    if case.name == "blasius":
        notes.append("boundary layer: no hydraulic diameter, so no Reynolds number is reported")
    elif viscosity is not None and density is not None and case.name not in _NO_THROUGHFLOW:
        weight = {"channel": 1.0, "half_channel": 1.0, "pipe_axis": 2.0 * _XI,
                  "pipe_wall": 2.0 * (1.0 - _XI)}[geometry]
        d_h = (4.0 if geometry == "half_channel" else 2.0) * length
        defs.append(("reynolds_number", "-",
                     lambda p: density * abs(float(np.dot(_W, profile(p, _XI) * weight))) * d_h / viscosity))

    lo, hi = np.asarray(case.lower), np.asarray(case.upper)
    p0 = np.asarray(result.normalized_params)
    span = np.maximum(hi - lo, 1e-12)
    if np.any(np.minimum(p0 - lo, hi - p0) / span < 1e-6):
        notes.append("a fitted parameter sits at its bound; the uncertainties are unreliable")

    samples = _samples(result, n_samples, seed)
    quantities: dict[str, Quantity] = {}
    for name, unit, fn in defs:
        vals = np.array([fn(row) for row in samples])
        if vals.size > 2:
            draws = vals[1:]
            std = float(np.std(draws, ddof=1))
            low, high = (float(q) for q in np.percentile(draws, [2.5, 97.5]))
        else:
            std, low, high = float("nan"), float("nan"), float("nan")
        quantities[name] = Quantity(name, float(vals[0]), std, unit, low, high)

    return Evaluation(case.name, geometry, quantities, notes)
